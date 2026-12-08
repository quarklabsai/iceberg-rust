// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Typed predicate DELETE on top of the copy-on-write primitive.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::RecordBatch;
use arrow_select::filter::filter_record_batch;

use super::{CowBatchRewrite, CowBatchRewriter, CowRewriteBuilder, CowRewriteResult};
use crate::arrow::rows_matching;
use crate::expr::{Bind, BoundPredicate, Predicate};
use crate::table::Table;
use crate::{Error, ErrorKind, Result};

/// Drops the rows for which a bound predicate is TRUE.
///
/// A row where the predicate is NULL (a comparison with a NULL value) is
/// kept, as in SQL `DELETE ... WHERE`. The predicate must be bound to the
/// schema the batches are read in.
pub struct DeleteMatchingRows {
    predicate: BoundPredicate,
    deleted: AtomicU64,
}

impl DeleteMatchingRows {
    /// Creates a rewriter for `predicate`, already bound to the read schema.
    pub fn new(predicate: BoundPredicate) -> Self {
        Self {
            predicate,
            deleted: AtomicU64::new(0),
        }
    }

    /// Rows dropped so far.
    pub fn deleted_rows(&self) -> u64 {
        self.deleted.load(Ordering::Relaxed)
    }
}

impl CowBatchRewriter for DeleteMatchingRows {
    fn rewrite_batch(&self, batch: RecordBatch) -> Result<CowBatchRewrite> {
        let matching = rows_matching(&self.predicate, &batch)?;
        let deleted = matching.true_count();
        self.deleted.fetch_add(deleted as u64, Ordering::Relaxed);
        if deleted == 0 {
            return Ok(CowBatchRewrite {
                output: Some(batch),
                changed: false,
            });
        }
        if deleted == batch.num_rows() {
            return Ok(CowBatchRewrite {
                output: None,
                changed: true,
            });
        }
        let keep = arrow_arith::boolean::not(&matching)
            .map_err(|err| Error::new(ErrorKind::Unexpected, err.to_string()))?;
        let kept = filter_record_batch(&batch, &keep)
            .map_err(|err| Error::new(ErrorKind::Unexpected, err.to_string()))?;
        Ok(CowBatchRewrite {
            output: Some(kept),
            changed: true,
        })
    }
}

/// Prepares a typed `DELETE WHERE predicate` against the current snapshot.
///
/// Plans the candidate files the predicate may touch, reads each one in
/// full, drops the rows for which the predicate is TRUE and writes the
/// remaining rows of each changed file to a replacement file. A file whose
/// rows are all deleted gets no replacement; a file with no matching row is
/// left alone. Nothing is committed: pass `removed_data_files` and
/// `added_data_files` to [`crate::transaction::Transaction::replace_files`]
/// pinned to the returned base snapshot. A result without changes needs no
/// commit at all. A table without a snapshot yields an empty result.
pub async fn prepare_delete(table: &Table, predicate: Predicate) -> Result<PreparedRewrite> {
    let metadata = table.metadata();
    let Some(snapshot) = metadata.current_snapshot() else {
        return Ok(PreparedRewrite {
            base_snapshot_id: None,
            rewrite: CowRewriteResult::default(),
            affected_rows: 0,
        });
    };
    let schema = snapshot.schema(metadata)?;
    let bound = predicate.bind(schema, true)?;
    let rewriter = Arc::new(DeleteMatchingRows::new(bound));
    let rewrite = CowRewriteBuilder::new(table)
        .with_snapshot_id(snapshot.snapshot_id())
        .with_predicate(predicate)
        .with_rewriter(rewriter.clone())
        .rewrite()
        .await?;
    Ok(PreparedRewrite {
        base_snapshot_id: Some(snapshot.snapshot_id()),
        rewrite,
        affected_rows: rewriter.deleted_rows(),
    })
}

/// The files a typed DELETE or UPDATE would remove and add, and the snapshot
/// they were computed from.
#[derive(Debug)]
pub struct PreparedRewrite {
    /// The snapshot the rows were read from; `None` for a table without data.
    pub base_snapshot_id: Option<i64>,
    /// Removed and added files and counters.
    pub rewrite: CowRewriteResult,
    /// Rows the predicate matched: deleted rows for a DELETE; for an UPDATE,
    /// every matched row, including rows that already held the assigned
    /// values (as SQL reports an UPDATE count).
    pub affected_rows: u64,
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use parquet::arrow::PARQUET_FIELD_ID_META_KEY;
    use tempfile::TempDir;

    use super::{PreparedRewrite, prepare_delete};
    use crate::expr::{Predicate, Reference};
    use crate::io::LocalFsStorageFactory;
    use crate::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder};
    use crate::spec::{Datum, NestedField, Operation, PrimitiveType, Schema, Type};
    use crate::table::Table;
    use crate::transaction::{ApplyTransactionAction, Transaction};
    use crate::{Catalog, CatalogBuilder, NamespaceIdent, TableCreation};

    pub(crate) struct Fixture {
        _dir: TempDir,
        catalog: Arc<dyn Catalog>,
        pub(crate) table: Table,
    }

    fn arrow_schema() -> Arc<ArrowSchema> {
        let field = |name: &str, data_type, id: i32| {
            Field::new(name, data_type, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                id.to_string(),
            )]))
        };
        Arc::new(ArrowSchema::new(vec![
            field("id", DataType::Int64, 1),
            field("name", DataType::Utf8, 2),
        ]))
    }

    /// A table with one data file per element of `files`.
    pub(crate) async fn fixture(files: Vec<Vec<(Option<i64>, &str)>>) -> Fixture {
        let dir = TempDir::new().unwrap();
        let warehouse = format!("file://{}", dir.path().join("warehouse").display());
        let catalog: Arc<dyn Catalog> = Arc::new(
            MemoryCatalogBuilder::default()
                .with_storage_factory(Arc::new(LocalFsStorageFactory))
                .load(
                    "memory",
                    HashMap::from([(MEMORY_CATALOG_WAREHOUSE.to_string(), warehouse)]),
                )
                .await
                .unwrap(),
        );
        let namespace = NamespaceIdent::new("ns".to_string());
        catalog
            .create_namespace(&namespace, HashMap::new())
            .await
            .unwrap();
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::optional(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                NestedField::optional(2, "name", Type::Primitive(PrimitiveType::String)).into(),
            ])
            .build()
            .unwrap();
        let mut table = catalog
            .create_table(
                &namespace,
                TableCreation::builder()
                    .name("delete_fixture".to_string())
                    .schema(schema)
                    .build(),
            )
            .await
            .unwrap();
        for rows in files {
            let batch = RecordBatch::try_new(arrow_schema(), vec![
                Arc::new(Int64Array::from(
                    rows.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(StringArray::from(
                    rows.iter().map(|(_, name)| *name).collect::<Vec<_>>(),
                )),
            ])
            .unwrap();
            let data_files = super::super::writer::write_replacement_batches(
                &table,
                table.metadata().current_schema().clone(),
                None,
                futures::stream::iter(vec![Ok(batch)]),
            )
            .await
            .unwrap();
            let tx = Transaction::new(&table);
            let tx = tx
                .fast_append()
                .add_data_files(data_files)
                .apply(tx)
                .unwrap();
            table = tx.commit(catalog.as_ref()).await.unwrap();
        }
        Fixture {
            _dir: dir,
            catalog,
            table,
        }
    }

    /// Runs the delete and commits it when it changes anything.
    async fn delete(fixture: &Fixture, predicate: Predicate) -> Table {
        let prepared = prepare_delete(&fixture.table, predicate).await.unwrap();
        commit(fixture, prepared).await
    }

    /// Commits a prepared rewrite through `replace_files` when it changes anything.
    pub(crate) async fn commit(fixture: &Fixture, prepared: PreparedRewrite) -> Table {
        assert_eq!(
            prepared.base_snapshot_id,
            fixture.table.metadata().current_snapshot_id()
        );
        if !prepared.rewrite.has_changes() {
            return fixture.table.clone();
        }
        let tx = Transaction::new(&fixture.table);
        let tx = tx
            .replace_files()
            .remove_data_files(prepared.rewrite.removed_data_files)
            .add_data_files(prepared.rewrite.added_data_files)
            .apply(tx)
            .unwrap();
        tx.commit(fixture.catalog.as_ref()).await.unwrap()
    }

    pub(crate) async fn rows(table: &Table) -> Vec<(Option<i64>, String)> {
        let batches: Vec<RecordBatch> = table
            .scan()
            .build()
            .unwrap()
            .to_arrow(Default::default())
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut rows = Vec::new();
        for batch in batches {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let names = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..batch.num_rows() {
                rows.push((
                    (!ids.is_null(i)).then(|| ids.value(i)),
                    names.value(i).to_string(),
                ));
            }
        }
        rows.sort();
        rows
    }

    pub(crate) fn files() -> Vec<Vec<(Option<i64>, &'static str)>> {
        vec![vec![(Some(1), "a"), (Some(2), "b"), (None, "n")], vec![
            (Some(4), "d"),
            (Some(5), "e"),
        ]]
    }

    #[tokio::test]
    async fn deletes_matching_rows_and_keeps_rows_where_the_predicate_is_null() {
        let fixture = fixture(files()).await;
        // NOT (id = 1): NULL for the NULL id, so that row stays.
        let table = delete(&fixture, !Reference::new("id").equal_to(Datum::long(1))).await;
        assert_eq!(rows(&table).await, [
            (None, "n".to_string()),
            (Some(1), "a".to_string())
        ]);
    }

    #[tokio::test]
    async fn a_partly_matching_file_is_rewritten_and_others_are_untouched() {
        let fixture = fixture(files()).await;
        let prepared = prepare_delete(
            &fixture.table,
            Reference::new("id").equal_to(Datum::long(2)),
        )
        .await
        .unwrap();
        assert_eq!(prepared.rewrite.removed_data_files.len(), 1);
        assert_eq!(prepared.rewrite.added_data_files.len(), 1);
        assert_eq!(prepared.rewrite.stats.output_rows, 2);
        assert_eq!(prepared.affected_rows, 1);

        let table = delete(&fixture, Reference::new("id").equal_to(Datum::long(2))).await;
        assert_eq!(rows(&table).await, [
            (None, "n".to_string()),
            (Some(1), "a".to_string()),
            (Some(4), "d".to_string()),
            (Some(5), "e".to_string()),
        ]);
        let summary = table.metadata().current_snapshot().unwrap().summary();
        assert_eq!(summary.operation, Operation::Overwrite);
    }

    #[tokio::test]
    async fn a_fully_deleted_file_is_removed_without_a_replacement() {
        let fixture = fixture(files()).await;
        let predicate = Reference::new("id").greater_than_or_equal_to(Datum::long(4));
        let prepared = prepare_delete(&fixture.table, predicate.clone())
            .await
            .unwrap();
        assert_eq!(prepared.rewrite.removed_data_files.len(), 1);
        assert!(prepared.rewrite.added_data_files.is_empty());

        let table = delete(&fixture, predicate).await;
        assert_eq!(
            table
                .metadata()
                .current_snapshot()
                .unwrap()
                .summary()
                .operation,
            Operation::Delete
        );
        assert_eq!(rows(&table).await.len(), 3);
    }

    #[tokio::test]
    async fn no_matching_row_writes_nothing() {
        let fixture = fixture(files()).await;
        let prepared = prepare_delete(
            &fixture.table,
            Reference::new("id").equal_to(Datum::long(99)),
        )
        .await
        .unwrap();
        assert!(!prepared.rewrite.has_changes());
        assert_eq!(prepared.rewrite.stats.output_rows, 0);
    }

    #[tokio::test]
    async fn a_table_without_data_needs_no_commit() {
        let fixture = fixture(vec![]).await;
        let prepared = prepare_delete(
            &fixture.table,
            Reference::new("id").equal_to(Datum::long(1)),
        )
        .await
        .unwrap();
        assert_eq!(prepared.base_snapshot_id, None);
        assert!(!prepared.rewrite.has_changes());
    }
}

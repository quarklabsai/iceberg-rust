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

//! Typed partial UPDATE with constant assignments on top of the
//! copy-on-write primitive.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_arith::boolean::and;
use arrow_array::{ArrayRef, RecordBatch, Scalar, new_null_array};
use arrow_cast::cast::cast;
use arrow_ord::cmp::distinct;
use arrow_select::zip::zip;
use parquet::arrow::PARQUET_FIELD_ID_META_KEY;

use super::{CowBatchRewrite, CowBatchRewriter, CowRewriteBuilder};
use crate::arrow::{get_arrow_datum, rows_matching, type_to_arrow_type};
use crate::cow_rewrite::delete::PreparedRewrite;
use crate::expr::{Bind, BoundPredicate, Predicate};
use crate::spec::{Datum, Schema, TableMetadata, Type};
use crate::table::Table;
use crate::{Error, ErrorKind, Result};

/// One `SET column = value` of an UPDATE, addressed by field id.
#[derive(Debug, Clone, PartialEq)]
pub struct Assignment {
    /// The field id of a top-level primitive column.
    pub field_id: i32,
    /// The new value; `None` sets the column to NULL.
    pub value: Option<Datum>,
}

impl Assignment {
    /// `SET <field_id> = value`.
    pub fn set(field_id: i32, value: Datum) -> Self {
        Self {
            field_id,
            value: Some(value),
        }
    }

    /// `SET <field_id> = NULL`.
    pub fn set_null(field_id: i32) -> Self {
        Self {
            field_id,
            value: None,
        }
    }
}

/// An assignment checked against the read schema, holding its value as a
/// one-element Arrow array of the column's type.
struct BoundAssignment {
    field_id: i32,
    value: ArrayRef,
}

/// Replaces the assigned columns of the rows for which a bound predicate is
/// TRUE. Rows where it is NULL, and every other column, are left unchanged.
/// A batch whose matched rows already hold the assigned values is reported
/// unchanged, so a value-preserving UPDATE writes nothing.
pub struct UpdateMatchingRows {
    predicate: BoundPredicate,
    assignments: Vec<BoundAssignment>,
    matched: AtomicU64,
}

impl CowBatchRewriter for UpdateMatchingRows {
    fn rewrite_batch(&self, batch: RecordBatch) -> Result<CowBatchRewrite> {
        let matching = rows_matching(&self.predicate, &batch)?;
        self.matched
            .fetch_add(matching.true_count() as u64, Ordering::Relaxed);
        if matching.true_count() == 0 {
            return Ok(CowBatchRewrite {
                output: Some(batch),
                changed: false,
            });
        }
        let arrow_err =
            |err: arrow_schema::ArrowError| Error::new(ErrorKind::Unexpected, err.to_string());
        let mut columns = batch.columns().to_vec();
        let mut changed = false;
        for assignment in &self.assignments {
            let index = column_index(&batch, assignment.field_id)?;
            let old = &columns[index];
            let value = Scalar::new(assignment.value.clone());
            let differs =
                and(&matching, &distinct(old, &value).map_err(arrow_err)?).map_err(arrow_err)?;
            if differs.true_count() == 0 {
                continue;
            }
            changed = true;
            columns[index] = zip(&matching, &value, old).map_err(arrow_err)?;
        }
        if !changed {
            return Ok(CowBatchRewrite {
                output: Some(batch),
                changed: false,
            });
        }
        let output = RecordBatch::try_new(batch.schema(), columns).map_err(arrow_err)?;
        Ok(CowBatchRewrite {
            output: Some(output),
            changed: true,
        })
    }
}

fn column_index(batch: &RecordBatch, field_id: i32) -> Result<usize> {
    batch
        .schema()
        .fields()
        .iter()
        .position(|field| {
            field
                .metadata()
                .get(PARQUET_FIELD_ID_META_KEY)
                .and_then(|id| id.parse::<i32>().ok())
                == Some(field_id)
        })
        .ok_or_else(|| {
            Error::new(
                ErrorKind::DataInvalid,
                format!("Column with field id {field_id} is not a top-level column of the batch"),
            )
        })
}

/// Checks each assignment against `schema` and the table's partition specs
/// and converts its value to the column's Arrow type.
fn bind_assignments(
    assignments: &[Assignment],
    schema: &Schema,
    metadata: &TableMetadata,
) -> Result<Vec<BoundAssignment>> {
    if assignments.is_empty() {
        return Err(Error::new(
            ErrorKind::PreconditionFailed,
            "An UPDATE needs at least one assignment",
        ));
    }
    let partition_sources: HashSet<i32> = metadata
        .partition_specs_iter()
        .flat_map(|spec| spec.fields().iter().map(|field| field.source_id))
        .collect();
    let mut seen = HashSet::new();
    assignments
        .iter()
        .map(|assignment| {
            let id = assignment.field_id;
            if !seen.insert(id) {
                return Err(Error::new(
                    ErrorKind::DataInvalid,
                    format!("Field id {id} is assigned more than once"),
                ));
            }
            let field = schema.as_struct().field_by_id(id).ok_or_else(|| {
                Error::new(
                    ErrorKind::DataInvalid,
                    format!("Field id {id} is not a top-level column of the table"),
                )
            })?;
            let Type::Primitive(primitive) = field.field_type.as_ref() else {
                return Err(Error::new(
                    ErrorKind::FeatureUnsupported,
                    format!("Column `{}` is nested and cannot be assigned", field.name),
                ));
            };
            if partition_sources.contains(&id) {
                return Err(Error::new(
                    ErrorKind::FeatureUnsupported,
                    format!(
                        "Column `{}` is a partition source; updating it would move rows between partitions",
                        field.name
                    ),
                ));
            }
            let arrow_type = type_to_arrow_type(&field.field_type)?;
            let value = match &assignment.value {
                None if field.required => {
                    return Err(Error::new(
                        ErrorKind::DataInvalid,
                        format!("Required column `{}` cannot be set to NULL", field.name),
                    ));
                }
                None => new_null_array(&arrow_type, 1),
                Some(datum) => {
                    if datum.data_type() != primitive {
                        return Err(Error::new(
                            ErrorKind::DataInvalid,
                            format!(
                                "Column `{}` is {primitive}, the assigned value is {}",
                                field.name,
                                datum.data_type()
                            ),
                        ));
                    }
                    let scalar = get_arrow_datum(datum)?;
                    let (array, _) = scalar.get();
                    cast(array, &arrow_type)
                        .map_err(|err| Error::new(ErrorKind::DataInvalid, err.to_string()))?
                }
            };
            Ok(BoundAssignment { field_id: id, value })
        })
        .collect()
}

/// Prepares `UPDATE ... SET assignments WHERE predicate` against the current
/// snapshot.
///
/// Only constant values are supported. Each assignment must name a top-level
/// primitive column that is not a partition source, with a value of exactly
/// the column's type; a required column cannot be set to NULL. Every changed
/// file is rewritten whole with the matched rows updated; files where no
/// matched row changes value are left alone, so a value-preserving UPDATE
/// returns no changes and needs no commit. Commit as for
/// [`super::prepare_delete`], with
/// [`crate::transaction::ReplaceKind::Overwrite`].
pub async fn prepare_update(
    table: &Table,
    predicate: Predicate,
    assignments: &[Assignment],
) -> Result<PreparedRewrite> {
    let metadata = table.metadata();
    let Some(snapshot) = metadata.current_snapshot() else {
        return Ok(PreparedRewrite {
            base_snapshot_id: None,
            rewrite: Default::default(),
            affected_rows: 0,
        });
    };
    let schema = snapshot.schema(metadata)?;
    let assignments = bind_assignments(assignments, &schema, metadata)?;
    let bound = predicate.bind(schema, true)?;
    let rewriter = Arc::new(UpdateMatchingRows {
        predicate: bound,
        assignments,
        matched: AtomicU64::new(0),
    });
    let rewrite = CowRewriteBuilder::new(table)
        .with_snapshot_id(snapshot.snapshot_id())
        .with_predicate(predicate)
        .with_rewriter(rewriter.clone())
        .rewrite()
        .await?;
    Ok(PreparedRewrite {
        base_snapshot_id: Some(snapshot.snapshot_id()),
        rewrite,
        affected_rows: rewriter.matched.load(Ordering::Relaxed),
    })
}

#[cfg(test)]
mod tests {
    use super::{Assignment, bind_assignments, prepare_update};
    use crate::ErrorKind;
    use crate::cow_rewrite::delete::tests::{commit, files, fixture, rows};
    use crate::expr::Reference;
    use crate::spec::{Datum, Operation};

    const ID: i32 = 1;
    const NAME: i32 = 2;

    #[tokio::test]
    async fn updates_matched_rows_and_leaves_null_predicate_rows_alone() {
        let fixture = fixture(files()).await;
        // NOT (id = 1) is NULL for the NULL id: that row keeps its name.
        let prepared = prepare_update(
            &fixture.table,
            !Reference::new("id").equal_to(Datum::long(1)),
            &[Assignment::set(NAME, Datum::string("x"))],
        )
        .await
        .unwrap();
        assert_eq!(prepared.rewrite.removed_data_files.len(), 2);
        assert_eq!(prepared.rewrite.added_data_files.len(), 2);
        assert_eq!(prepared.affected_rows, 3);
        let table = commit(&fixture, prepared).await;
        assert_eq!(rows(&table).await, [
            (None, "n".to_string()),
            (Some(1), "a".to_string()),
            (Some(2), "x".to_string()),
            (Some(4), "x".to_string()),
            (Some(5), "x".to_string()),
        ]);
        assert_eq!(
            table
                .metadata()
                .current_snapshot()
                .unwrap()
                .summary()
                .operation,
            Operation::Overwrite
        );
    }

    #[tokio::test]
    async fn setting_null_and_untouched_files() {
        let fixture = fixture(files()).await;
        let prepared = prepare_update(
            &fixture.table,
            Reference::new("name").equal_to(Datum::string("d")),
            &[Assignment::set_null(ID)],
        )
        .await
        .unwrap();
        assert_eq!(prepared.rewrite.removed_data_files.len(), 1);
        let table = commit(&fixture, prepared).await;
        assert_eq!(rows(&table).await, [
            (None, "d".to_string()),
            (None, "n".to_string()),
            (Some(1), "a".to_string()),
            (Some(2), "b".to_string()),
            (Some(5), "e".to_string()),
        ]);
    }

    #[tokio::test]
    async fn a_value_preserving_update_writes_nothing() {
        let fixture = fixture(files()).await;
        let prepared = prepare_update(
            &fixture.table,
            Reference::new("id").equal_to(Datum::long(2)),
            &[Assignment::set(NAME, Datum::string("b"))],
        )
        .await
        .unwrap();
        assert!(!prepared.rewrite.has_changes());
        // The matched row counts even though its value did not change.
        assert_eq!(prepared.affected_rows, 1);
    }

    #[tokio::test]
    async fn invalid_assignments_are_refused_before_reading() {
        let fixture = fixture(files()).await;
        let predicate = || Reference::new("id").equal_to(Datum::long(1));
        let refused = |assignments: Vec<Assignment>| {
            let table = fixture.table.clone();
            let predicate = predicate();
            async move {
                prepare_update(&table, predicate, &assignments)
                    .await
                    .unwrap_err()
            }
        };
        assert_eq!(refused(vec![]).await.kind(), ErrorKind::PreconditionFailed);
        assert_eq!(
            refused(vec![Assignment::set(99, Datum::long(1))])
                .await
                .kind(),
            ErrorKind::DataInvalid
        );
        assert_eq!(
            refused(vec![Assignment::set(NAME, Datum::long(1))])
                .await
                .kind(),
            ErrorKind::DataInvalid
        );
        assert_eq!(
            refused(vec![
                Assignment::set(NAME, Datum::string("x")),
                Assignment::set(NAME, Datum::string("y")),
            ])
            .await
            .kind(),
            ErrorKind::DataInvalid
        );
    }

    #[test]
    fn a_partition_source_column_cannot_be_assigned() {
        let table = crate::transaction::tests::make_v2_minimal_table();
        let metadata = table.metadata();
        let source_id = metadata.default_partition_spec().fields()[0].source_id;
        let schema = metadata.current_schema();
        assert_eq!(
            schema
                .field_by_id(source_id)
                .unwrap()
                .field_type
                .to_string(),
            "long"
        );
        let err = bind_assignments(
            &[Assignment::set(source_id, Datum::long(1))],
            schema,
            metadata,
        )
        .err()
        .expect("a partition source is refused");
        assert_eq!(err.kind(), ErrorKind::FeatureUnsupported);
    }
}

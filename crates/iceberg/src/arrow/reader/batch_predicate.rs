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

//! Evaluate a bound predicate against decoded record batches.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, Schema as ArrowSchema};
use arrow_select::filter::prep_null_mask_filter;

use super::PredicateConverter;
use super::predicate_visitor::CollectFieldIdVisitor;
use super::projection::{build_field_id_map, parquet_field_id};
use crate::error::{Result, invalid_data};
use crate::expr::BoundPredicate;
use crate::expr::visitors::bound_predicate_visitor::visit;

/// Returns, for each row of `batch`, whether `predicate` evaluates to TRUE.
///
/// Rows where it evaluates to NULL (SQL three-valued logic: a comparison with
/// a NULL value) are `false`, so a caller deleting matching rows keeps them.
/// Every column the predicate references must be a top-level primitive column
/// of `batch` carrying its Iceberg field id; a missing column is an error
/// rather than being treated as NULL, because the batch is expected to hold
/// the full projection of the schema the predicate was bound to.
pub(crate) fn rows_matching(
    predicate: &BoundPredicate,
    batch: &RecordBatch,
) -> Result<BooleanArray> {
    let mut collector = CollectFieldIdVisitor {
        field_ids: HashSet::new(),
    };
    visit(&mut collector, predicate)?;
    let field_ids = collector.field_ids();

    let schema = batch.schema();
    let mut indices = Vec::with_capacity(field_ids.len());
    for field_id in &field_ids {
        let index = schema
            .fields()
            .iter()
            .position(|field| parquet_field_id(field) == Some(*field_id))
            .ok_or_else(|| {
                invalid_data!(
                    "Column with field id {field_id} is not a top-level column of the batch"
                )
            })?;
        if matches!(
            schema.field(index).data_type(),
            DataType::Struct(_)
                | DataType::List(_)
                | DataType::LargeList(_)
                | DataType::FixedSizeList(_, _)
                | DataType::Map(_, _)
        ) {
            return Err(invalid_data!(
                "Column `{}` is nested; predicates on nested columns are not supported here",
                schema.field(index).name()
            ));
        }
        indices.push(index);
    }
    indices.sort_unstable();

    // The converter addresses columns by their position among the required
    // leaves, so evaluate on a batch holding exactly those columns, in leaf
    // order, as the reader's row filter does.
    let projected_schema = Arc::new(schema.project(&indices)?);
    let projected = RecordBatch::try_new_with_options(
        projected_schema.clone(),
        indices.iter().map(|&i| batch.column(i).clone()).collect(),
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?;
    let parquet_schema = parquet::arrow::ArrowSchemaConverter::new()
        .convert(projected_schema.as_ref() as &ArrowSchema)
        .map_err(|err| invalid_data!("Cannot describe the predicate columns: {err}"))?;
    let column_map = build_field_id_map(&parquet_schema)?
        .ok_or_else(|| invalid_data!("Predicate columns must carry field ids"))?;
    let column_indices: Vec<usize> = (0..indices.len()).collect();
    let mut converter = PredicateConverter {
        parquet_schema: &parquet_schema,
        column_map: &column_map,
        column_indices: &column_indices,
    };
    let mut evaluate = visit(&mut converter, predicate)?;
    let result = evaluate(projected)?;
    // `prep_null_mask_filter` requires a null buffer.
    Ok(if result.null_count() == 0 {
        result
    } else {
        prep_null_mask_filter(&result)
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use parquet::arrow::PARQUET_FIELD_ID_META_KEY;

    use super::rows_matching;
    use crate::expr::{Bind, Reference};
    use crate::spec::{Datum, NestedField, PrimitiveType, Schema, Type};

    fn schema() -> Arc<Schema> {
        Arc::new(
            Schema::builder()
                .with_fields(vec![
                    Arc::new(NestedField::optional(
                        1,
                        "id",
                        Type::Primitive(PrimitiveType::Long),
                    )),
                    Arc::new(NestedField::optional(
                        2,
                        "name",
                        Type::Primitive(PrimitiveType::String),
                    )),
                ])
                .build()
                .unwrap(),
        )
    }

    fn field(name: &str, data_type: DataType, id: i32) -> Field {
        Field::new(name, data_type, true).with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_string(),
            id.to_string(),
        )]))
    }

    fn batch() -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![
            field("id", DataType::Int64, 1),
            field("name", DataType::Utf8, 2),
        ]));
        RecordBatch::try_new(schema, vec![
            Arc::new(Int64Array::from(vec![Some(1), Some(2), None, Some(4)])) as ArrayRef,
            Arc::new(StringArray::from(vec![
                Some("a"),
                None,
                Some("c"),
                Some("d"),
            ])),
        ])
        .unwrap()
    }

    fn eval(predicate: crate::expr::Predicate) -> Vec<bool> {
        let bound = predicate.bind(schema(), true).unwrap();
        rows_matching(&bound, &batch())
            .unwrap()
            .iter()
            .map(|v| v.unwrap())
            .collect()
    }

    #[test]
    fn null_comparisons_never_match() {
        assert_eq!(eval(Reference::new("id").equal_to(Datum::long(2))), [
            false, true, false, false
        ]);
        // NOT (id = 2) is NULL for the NULL id, so that row does not match.
        assert_eq!(eval(!Reference::new("id").equal_to(Datum::long(2))), [
            true, false, false, true
        ]);
        assert_eq!(eval(Reference::new("id").not_equal_to(Datum::long(2))), [
            true, false, false, true
        ]);
        assert_eq!(eval(Reference::new("id").is_null()), [
            false, false, true, false
        ]);
    }

    #[test]
    fn and_or_follow_three_valued_logic() {
        // NULL id OR name = 'c' is TRUE for row 3.
        let predicate = Reference::new("id")
            .greater_than(Datum::long(3))
            .or(Reference::new("name").equal_to(Datum::string("c")));
        assert_eq!(eval(predicate), [false, false, true, true]);
        // id < 3 AND name IS NOT NULL: row 2 has a NULL name.
        let predicate = Reference::new("id")
            .less_than(Datum::long(3))
            .and(Reference::new("name").is_not_null());
        assert_eq!(eval(predicate), [true, false, false, false]);
    }

    #[test]
    fn a_column_missing_from_the_batch_is_an_error() {
        let bound = Reference::new("name")
            .equal_to(Datum::string("a"))
            .bind(schema(), true)
            .unwrap();
        let only_id = batch().project(&[0]).unwrap();
        assert!(rows_matching(&bound, &only_id).is_err());
    }
}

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

//! Replace an exact set of data files with another in one snapshot.

use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use uuid::Uuid;

use crate::error::{Result, invalid_data};
use crate::spec::{
    DataContentType, DataFile, ManifestContentType, ManifestFile, ManifestStatus, Operation,
};
use crate::table::Table;
use crate::transaction::action::CommitStatus;
use crate::transaction::snapshot::simple::validated_added_data_files;
use crate::transaction::snapshot::{
    SnapshotCommitInput, current_manifests, generate_snapshot_id, manifest_list_path,
    manifest_path, new_manifest_writer, validate_files_not_live, write_added_manifest,
    write_snapshot_commit,
};
use crate::transaction::{ActionCommit, TransactionAction};
use crate::{Error, ErrorKind, TableRequirement};

/// What a replacement means for the rows of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplaceKind {
    /// The rows change: rows are deleted or updated. Committed as an
    /// `overwrite` snapshot, or `delete` when no file is added.
    Overwrite,
    /// The rows do not change, only their layout (compaction). Committed as a
    /// `replace` snapshot, which readers of incremental changes skip.
    Rewrite,
}

/// Replaces an exact set of live data files with new ones in one snapshot.
///
/// Each attempt reads the current snapshot and refuses, without retrying, a
/// base where any removed file is not live with exactly the given descriptor,
/// or where an added file is already live. Every other live file is kept with
/// its original snapshot id and sequence numbers. The commit requires the
/// table UUID, the `main` head of that base, and, when given, the schema and
/// partition spec the caller planned against.
///
/// Only data files are supported, on tables whose current snapshot has no
/// live delete files.
#[derive(Clone)]
pub struct ReplaceFilesAction {
    kind: ReplaceKind,
    removed: Vec<DataFile>,
    added: Vec<DataFile>,
    commit_uuid: Option<Uuid>,
    snapshot_properties: HashMap<String, String>,
    expected_schema_id: Option<i32>,
    expected_spec_id: Option<i32>,
}

impl ReplaceFilesAction {
    pub(crate) fn new() -> Self {
        Self {
            kind: ReplaceKind::Overwrite,
            removed: vec![],
            added: vec![],
            commit_uuid: None,
            snapshot_properties: HashMap::new(),
            expected_schema_id: None,
            expected_spec_id: None,
        }
    }

    /// Set what the replacement means for the rows. Defaults to
    /// [`ReplaceKind::Overwrite`].
    pub fn with_kind(mut self, kind: ReplaceKind) -> Self {
        self.kind = kind;
        self
    }

    /// Data files to remove. Each must be live in the base snapshot with
    /// exactly this descriptor.
    pub fn remove_data_files(mut self, data_files: impl IntoIterator<Item = DataFile>) -> Self {
        self.removed.extend(data_files);
        self
    }

    /// Data files to add. None may be live in the base snapshot.
    pub fn add_data_files(mut self, data_files: impl IntoIterator<Item = DataFile>) -> Self {
        self.added.extend(data_files);
        self
    }

    /// Set the commit UUID, which names the metadata files this action writes.
    pub fn set_commit_uuid(mut self, commit_uuid: Uuid) -> Self {
        self.commit_uuid = Some(commit_uuid);
        self
    }

    /// Set snapshot summary properties.
    pub fn set_snapshot_properties(mut self, snapshot_properties: HashMap<String, String>) -> Self {
        self.snapshot_properties = snapshot_properties;
        self
    }

    /// Require the table's current schema to be `schema_id`.
    pub fn expect_schema_id(mut self, schema_id: i32) -> Self {
        self.expected_schema_id = Some(schema_id);
        self
    }

    /// Require the table's default partition spec to be `spec_id`.
    pub fn expect_default_spec_id(mut self, spec_id: i32) -> Self {
        self.expected_spec_id = Some(spec_id);
        self
    }

    /// Checks the parts of this action that do not depend on the table.
    fn validate(&self) -> Result<()> {
        if self.removed.is_empty() {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "A replacement must remove at least one data file; use fast_append to only add",
            ));
        }
        if self.kind == ReplaceKind::Rewrite && self.added.is_empty() {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "A rewrite must add the files that replace the removed ones",
            ));
        }
        let mut seen = HashSet::new();
        for data_file in self.removed.iter().chain(&self.added) {
            if data_file.content_type() != DataContentType::Data {
                return Err(invalid_data!(
                    "Only data files can be replaced, got {:?} for {}",
                    data_file.content_type(),
                    data_file.file_path()
                ));
            }
            if !seen.insert(data_file.file_path()) {
                return Err(invalid_data!(
                    "Data file {} appears more than once in the replacement",
                    data_file.file_path()
                ));
            }
        }
        Ok(())
    }

    /// Checks the caller's schema and spec expectations against this attempt's base.
    fn validate_base(&self, table: &Table) -> Result<()> {
        let metadata = table.metadata();
        if let Some(expected) = self.expected_schema_id
            && metadata.current_schema_id() != expected
        {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                format!(
                    "Current schema is {}, the replacement expects {expected}",
                    metadata.current_schema_id()
                ),
            ));
        }
        if let Some(expected) = self.expected_spec_id
            && metadata.default_partition_spec_id() != expected
        {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                format!(
                    "Default partition spec is {}, the replacement expects {expected}",
                    metadata.default_partition_spec_id()
                ),
            ));
        }
        if metadata.current_snapshot().is_none() {
            return Err(Error::new(
                ErrorKind::PreconditionFailed,
                "The table has no snapshot, so no file can be removed",
            ));
        }
        Ok(())
    }

    fn operation(&self) -> Operation {
        match (self.kind, self.added.is_empty()) {
            (ReplaceKind::Rewrite, _) => Operation::Replace,
            (ReplaceKind::Overwrite, true) => Operation::Delete,
            (ReplaceKind::Overwrite, false) => Operation::Overwrite,
        }
    }
}

/// Retry-persistent state: one commit UUID and snapshot id per logical
/// execution, fresh metadata paths per attempt.
pub struct ReplaceFilesState {
    commit_uuid: Uuid,
    snapshot_id: Option<i64>,
    attempt: u64,
    manifest_counter: u64,
}

impl ReplaceFilesState {
    fn next_manifest_path(&mut self, table: &Table) -> Result<String> {
        let path = manifest_path(table, self.commit_uuid, self.manifest_counter)?;
        self.manifest_counter += 1;
        Ok(path)
    }
}

#[async_trait]
impl TransactionAction for ReplaceFilesAction {
    type State = ReplaceFilesState;

    fn new_state(&self) -> ReplaceFilesState {
        ReplaceFilesState {
            commit_uuid: self.commit_uuid.unwrap_or_else(Uuid::now_v7),
            snapshot_id: None,
            attempt: 0,
            manifest_counter: 0,
        }
    }

    async fn commit(&self, state: &mut ReplaceFilesState, table: &Table) -> Result<ActionCommit> {
        self.validate()?;
        self.validate_base(table)?;
        validate_files_not_live(table, &self.added).await?;

        let snapshot_id = *state
            .snapshot_id
            .get_or_insert_with(|| generate_snapshot_id(table));
        let metadata = table.metadata();

        let removed: HashMap<&str, &DataFile> = self
            .removed
            .iter()
            .map(|data_file| (data_file.file_path(), data_file))
            .collect();
        let mut found: HashSet<String> = HashSet::new();
        let mut manifests = Vec::new();

        for manifest_file in current_manifests(table).await? {
            if manifest_file.content == ManifestContentType::Deletes {
                if manifest_file.has_added_files() || manifest_file.has_existing_files() {
                    return Err(Error::new(
                        ErrorKind::FeatureUnsupported,
                        "Replacing data files of a table with live delete files is not supported",
                    ));
                }
                manifests.push(manifest_file);
                continue;
            }
            let manifest = table.object_cache().get_manifest(&manifest_file).await?;
            let touched = manifest
                .entries()
                .iter()
                .any(|entry| entry.is_alive() && removed.contains_key(entry.file_path()));
            if !touched {
                manifests.push(manifest_file);
                continue;
            }
            manifests.push(
                rewrite_manifest(
                    table,
                    state.next_manifest_path(table)?,
                    snapshot_id,
                    &manifest_file,
                    &manifest,
                    &removed,
                    &mut found,
                )
                .await?,
            );
        }

        let missing: Vec<&str> = self
            .removed
            .iter()
            .map(DataFile::file_path)
            .filter(|path| !found.contains(*path))
            .collect();
        if !missing.is_empty() {
            return Err(invalid_data!(
                "Cannot remove files that are not live in the current snapshot: {}",
                missing.join(", ")
            ));
        }

        for group in validated_added_data_files(table, &self.added)? {
            let path = state.next_manifest_path(table)?;
            manifests.push(
                write_added_manifest(
                    table,
                    path,
                    snapshot_id,
                    ManifestContentType::Data,
                    group.partition_spec.spec_id(),
                    group.data_files.iter().copied(),
                )
                .await?,
            );
        }

        let manifest_list_path =
            manifest_list_path(table, snapshot_id, state.attempt, state.commit_uuid)?;
        state.attempt += 1;

        let commit = write_snapshot_commit(table, SnapshotCommitInput {
            snapshot_id,
            manifest_list_path,
            operation: self.operation(),
            properties: self.snapshot_properties.clone(),
            added_files: &self.added,
            removed_files: &self.removed,
            // Tables with live delete files are refused above, so no delete
            // file is removed.
            removed_delete_files: &[],
            manifests,
            truncate_full_table: false,
        })
        .await?;

        Ok(commit.with_requirements([
            TableRequirement::CurrentSchemaIdMatch {
                current_schema_id: metadata.current_schema_id(),
            },
            TableRequirement::DefaultSpecIdMatch {
                default_spec_id: metadata.default_partition_spec_id(),
            },
        ]))
    }

    async fn cleanup(self, _state: ReplaceFilesState, _table: &Table, _status: CommitStatus) {
        // TODO(#3417): remove the action's uncommitted artifacts once terminal
        // cleanup is wired up.
    }
}

/// Rewrites one data manifest: removed files become `Deleted` entries of this
/// snapshot, every other live entry is kept as `Existing` with its original
/// snapshot id and sequence numbers, and entries already deleted by an earlier
/// snapshot are dropped (they are recorded in that snapshot's manifests).
async fn rewrite_manifest(
    table: &Table,
    path: String,
    snapshot_id: i64,
    manifest_file: &ManifestFile,
    manifest: &crate::spec::Manifest,
    removed: &HashMap<&str, &DataFile>,
    found: &mut HashSet<String>,
) -> Result<ManifestFile> {
    let metadata = table.metadata();
    let partition_spec = metadata
        .partition_spec_by_id(manifest_file.partition_spec_id)
        .ok_or_else(|| {
            invalid_data!(
                "Cannot find partition spec {} for manifest {}",
                manifest_file.partition_spec_id,
                manifest_file.manifest_path
            )
        })?
        .clone();
    let mut writer = new_manifest_writer(
        table,
        path,
        snapshot_id,
        ManifestContentType::Data,
        metadata.current_schema().clone(),
        partition_spec,
    )?;
    for entry in manifest.entries() {
        if entry.status() == ManifestStatus::Deleted {
            continue;
        }
        let entry = entry.as_ref().clone();
        match removed.get(entry.file_path()) {
            Some(expected) => {
                if entry.data_file() != *expected {
                    return Err(invalid_data!(
                        "The descriptor of {} differs from the live file in the table",
                        entry.file_path()
                    ));
                }
                if !found.insert(entry.file_path().to_string()) {
                    return Err(invalid_data!(
                        "Data file {} is live more than once in the current snapshot",
                        entry.file_path()
                    ));
                }
                writer.add_delete_entry(entry)?;
            }
            None => writer.add_existing_entry(entry)?,
        }
    }
    writer.write_manifest_file().await
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::ReplaceKind;
    use crate::spec::{
        DataContentType, DataFile, DataFileBuilder, DataFileFormat, Literal, ManifestStatus,
        Operation, Struct,
    };
    use crate::table::Table;
    use crate::transaction::{Transaction, TransactionAction};
    use crate::{ErrorKind, TableRequirement};

    fn data_file(table: &Table, path: &str, record_count: u64) -> DataFile {
        DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path(path.to_string())
            .file_format(DataFileFormat::Parquet)
            .file_size_in_bytes(100)
            .record_count(record_count)
            .partition_spec_id(table.metadata().default_partition_spec_id())
            .partition(Struct::from_iter([Some(Literal::long(300))]))
            .build()
            .unwrap()
    }

    /// Runs one attempt of `action` against `table` and applies its updates.
    async fn commit<A: TransactionAction>(action: A, table: &Table) -> crate::Result<Table> {
        let mut state = action.new_state();
        let mut commit = action.commit(&mut state, table).await?;
        Ok(Transaction::update_table_metadata(table.clone(), &commit.take_updates()).unwrap())
    }

    async fn append(table: &Table, files: Vec<DataFile>) -> Table {
        let tx = Transaction::new(table);
        commit(tx.fast_append().add_data_files(files), table)
            .await
            .unwrap()
    }

    /// Live file paths of the current snapshot, with each file's data sequence number.
    async fn live(table: &Table) -> HashMap<String, Option<i64>> {
        let snapshot = table.metadata().current_snapshot().unwrap();
        let list = table.manifest_list_reader(snapshot).load().await.unwrap();
        let mut live = HashMap::new();
        for manifest_file in list.consume_entries() {
            let manifest = table
                .object_cache()
                .get_manifest(&manifest_file)
                .await
                .unwrap();
            for entry in manifest.entries().iter().filter(|e| e.is_alive()) {
                assert!(
                    live.insert(entry.file_path().to_string(), entry.sequence_number())
                        .is_none(),
                    "{} live twice",
                    entry.file_path()
                );
            }
        }
        live
    }

    /// Entries this snapshot marked deleted, by path.
    async fn deleted_now(table: &Table) -> HashSet<String> {
        let snapshot = table.metadata().current_snapshot().unwrap();
        let list = table.manifest_list_reader(snapshot).load().await.unwrap();
        let mut deleted = HashSet::new();
        for manifest_file in list.consume_entries() {
            let manifest = table
                .object_cache()
                .get_manifest(&manifest_file)
                .await
                .unwrap();
            for entry in manifest.entries() {
                if entry.status() == ManifestStatus::Deleted
                    && entry.snapshot_id() == Some(snapshot.snapshot_id())
                {
                    deleted.insert(entry.file_path().to_string());
                }
            }
        }
        deleted
    }

    #[tokio::test]
    async fn replace_keeps_untouched_files_and_their_sequence_numbers() {
        let table = crate::transaction::tests::make_v2_minimal_table();
        let a = data_file(&table, "test/a.parquet", 1);
        let b = data_file(&table, "test/b.parquet", 2);
        let table = append(&table, vec![a.clone(), b.clone()]).await;
        let c = data_file(&table, "test/c.parquet", 3);
        let table = append(&table, vec![c.clone()]).await;
        let before = live(&table).await;

        let d = data_file(&table, "test/d.parquet", 1);
        let tx = Transaction::new(&table);
        let action = tx
            .replace_files()
            .remove_data_files([a.clone()])
            .add_data_files([d.clone()]);
        let table = commit(action, &table).await.unwrap();

        let after = live(&table).await;
        let mut paths: Vec<_> = after.keys().cloned().collect();
        paths.sort();
        assert_eq!(paths, [
            "test/b.parquet",
            "test/c.parquet",
            "test/d.parquet"
        ]);
        assert_eq!(after["test/b.parquet"], before["test/b.parquet"]);
        assert_eq!(after["test/c.parquet"], before["test/c.parquet"]);
        assert_eq!(
            deleted_now(&table).await,
            HashSet::from(["test/a.parquet".to_string()])
        );
        let summary = table.metadata().current_snapshot().unwrap().summary();
        assert_eq!(summary.operation, Operation::Overwrite);
        assert_eq!(summary.additional_properties["deleted-data-files"], "1");
        assert_eq!(summary.additional_properties["added-data-files"], "1");
        assert_eq!(summary.additional_properties["total-data-files"], "3");
    }

    #[tokio::test]
    async fn operation_follows_the_kind_and_whether_files_are_added() {
        let table = crate::transaction::tests::make_v2_minimal_table();
        let a = data_file(&table, "test/a.parquet", 1);
        let b = data_file(&table, "test/b.parquet", 1);
        let table = append(&table, vec![a.clone(), b.clone()]).await;

        let rewrite = Transaction::new(&table)
            .replace_files()
            .with_kind(ReplaceKind::Rewrite)
            .remove_data_files([a.clone()])
            .add_data_files([data_file(&table, "test/a2.parquet", 1)]);
        let rewritten = commit(rewrite, &table).await.unwrap();
        assert_eq!(
            rewritten
                .metadata()
                .current_snapshot()
                .unwrap()
                .summary()
                .operation,
            Operation::Replace
        );
        let props = &rewritten
            .metadata()
            .current_snapshot()
            .unwrap()
            .summary()
            .additional_properties;
        assert_eq!(props["total-data-files"], "2");
        assert_eq!(props["total-records"], "2");

        let delete = Transaction::new(&table)
            .replace_files()
            .remove_data_files([b.clone()]);
        let deleted = commit(delete, &table).await.unwrap();
        assert_eq!(
            deleted
                .metadata()
                .current_snapshot()
                .unwrap()
                .summary()
                .operation,
            Operation::Delete
        );
        let mut paths: Vec<_> = live(&deleted).await.into_keys().collect();
        paths.sort();
        assert_eq!(paths, ["test/a.parquet"]);

        let empty_rewrite = Transaction::new(&table)
            .replace_files()
            .with_kind(ReplaceKind::Rewrite)
            .remove_data_files([a.clone()]);
        assert_eq!(
            commit(empty_rewrite, &table).await.unwrap_err().kind(),
            ErrorKind::PreconditionFailed
        );
    }

    #[tokio::test]
    async fn a_removed_file_must_be_live_with_exactly_that_descriptor() {
        let table = crate::transaction::tests::make_v2_minimal_table();
        let a = data_file(&table, "test/a.parquet", 1);
        let table = append(&table, vec![a.clone()]).await;

        let absent = Transaction::new(&table)
            .replace_files()
            .remove_data_files([data_file(&table, "test/absent.parquet", 1)]);
        let err = commit(absent, &table).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::DataInvalid);
        assert!(err.message().contains("test/absent.parquet"));

        let mismatched = Transaction::new(&table)
            .replace_files()
            .remove_data_files([data_file(&table, "test/a.parquet", 99)]);
        let err = commit(mismatched, &table).await.unwrap_err();
        assert!(err.message().contains("differs"), "{err}");

        // A file another commit already removed is refused on the next base.
        let first = Transaction::new(&table)
            .replace_files()
            .remove_data_files([a.clone()]);
        let action = first.clone();
        let mut state = action.new_state();
        let table_after_first = commit(first, &table).await.unwrap();
        let err = action
            .commit(&mut state, &table_after_first)
            .await
            .err()
            .expect("a removed file is no longer live");
        assert!(err.message().contains("not live"), "{err}");
    }

    #[tokio::test]
    async fn an_added_file_must_not_already_be_live() {
        let table = crate::transaction::tests::make_v2_minimal_table();
        let a = data_file(&table, "test/a.parquet", 1);
        let b = data_file(&table, "test/b.parquet", 1);
        let table = append(&table, vec![a.clone(), b.clone()]).await;
        let action = Transaction::new(&table)
            .replace_files()
            .remove_data_files([a.clone()])
            .add_data_files([b.clone()]);
        assert_eq!(
            commit(action, &table).await.unwrap_err().kind(),
            ErrorKind::DataInvalid
        );
    }

    #[tokio::test]
    async fn the_commit_requires_uuid_head_schema_and_spec() {
        let table = crate::transaction::tests::make_v2_minimal_table();
        let a = data_file(&table, "test/a.parquet", 1);
        let table = append(&table, vec![a.clone()]).await;
        let metadata = table.metadata();
        let action = Transaction::new(&table)
            .replace_files()
            .remove_data_files([a.clone()])
            .expect_schema_id(metadata.current_schema_id())
            .expect_default_spec_id(metadata.default_partition_spec_id());
        let mut state = action.new_state();
        let mut action_commit = action.commit(&mut state, &table).await.unwrap();
        let requirements = action_commit.take_requirements();
        for expected in [
            TableRequirement::UuidMatch {
                uuid: metadata.uuid(),
            },
            TableRequirement::RefSnapshotIdMatch {
                r#ref: "main".to_string(),
                snapshot_id: metadata.current_snapshot_id(),
            },
            TableRequirement::CurrentSchemaIdMatch {
                current_schema_id: metadata.current_schema_id(),
            },
            TableRequirement::DefaultSpecIdMatch {
                default_spec_id: metadata.default_partition_spec_id(),
            },
        ] {
            assert!(requirements.contains(&expected), "missing {expected:?}");
        }

        let stale = Transaction::new(&table)
            .replace_files()
            .remove_data_files([a])
            .expect_schema_id(metadata.current_schema_id() + 1);
        assert_eq!(
            commit(stale, &table).await.unwrap_err().kind(),
            ErrorKind::PreconditionFailed
        );
    }
}

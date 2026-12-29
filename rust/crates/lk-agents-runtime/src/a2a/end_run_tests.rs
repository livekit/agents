use super::*;
use lk_agents_abi::storage::context::{AppStatement, ContextScopeWrite};
use lk_agents_storage::testing::Backend;
use serde_json::json;

/// A handler that returns after its task's outcome keeps all of its writes or, when another
/// handler changed the context it saved, none.
#[tokio::test]
async fn a_late_return_is_kept_or_dropped_as_a_whole() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let thread = fixture.thread().await;
    let partition = thread.partition("desk");
    let holder = lk_agents_storage::Holder::new("worker");
    let save = |nights: i64, expected_revision: i64| ContextScopeWrite {
        expected_revision,
        scope: ContextScope {
            scope_id: "root".into(),
            revision: expected_revision + 1,
            fields: [("nights".to_owned(), json!(nights))].into_iter().collect(),
            ..Default::default()
        },
    };
    let mut declared = save(1, 0);
    declared.scope.contracts.insert("nights".into(), json!({"type": "integer"}));
    let kept = (RunOutcome::Completed, None);
    let dropped = (RunOutcome::Failed, Some("context-version-conflict".to_owned()));
    // each return inserts the next key, so a row that was dropped leaves its key free
    for (id, write, end, stored, next) in [
        ("first", save(1, 0), kept.clone(), (1, 1), 1),
        ("equal", save(1, 0), kept.clone(), (1, 1), 2),
        ("stale", save(2, 0), dropped.clone(), (1, 1), 3),
        ("stale contract", declared, dropped, (1, 1), 3),
        ("fresh", save(2, 1), kept, (2, 2), 3),
    ] {
        let run = partition.open(RunOptions::new(id, ""), &holder).await.unwrap();
        let mut run = Run::new(run).await.unwrap();
        let statement = |sql: String| AppStatement { sql, params: Vec::new() };
        end_run(
            &mut run,
            RunEnd {
                outcome: RunOutcome::Completed,
                reason: None,
                state: None,
                scope_writes: vec![write],
                app_writes: vec![
                    statement("CREATE TABLE IF NOT EXISTS returns (id INTEGER PRIMARY KEY)".into()),
                    statement(format!("INSERT INTO returns VALUES ({next})")),
                ],
                after_outcome: true,
                usage: Default::default(),
            },
        );
        run.commit(Default::default()).await.unwrap();

        let scopes = thread.context_scopes("desk").await.unwrap();
        assert_eq!((scopes[0].revision, &scopes[0].fields["nights"]), (stored.0, &json!(stored.1)));
        let runs = partition.runs(10).await.unwrap();
        let ended = runs.iter().find(|run| run.run_id == id).unwrap();
        assert_eq!((ended.outcome.unwrap(), ended.reason.clone()), end, "{id}");
    }
    fixture.cleanup(&[&thread]).await;
}

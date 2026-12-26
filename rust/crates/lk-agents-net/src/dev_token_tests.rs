use super::*;
use crate::job_token::{JobToken, JobTokens};
use livekit_token::AccessToken;
use lk_agents_abi::VirtualClock;
use parking_lot::Mutex;
use serde_json::Value;
use std::sync::Arc;

const ENDPOINT: &str = "https://project.test/agents/desk/dev/office";

struct Job {
    job_grants: JobGrants,
    asked: Arc<Mutex<Vec<Value>>>,
}

impl Job {
    fn new(name: &str, thread: Option<&str>) -> Self {
        let job = JobKey(name.into());
        let asked = Arc::new(Mutex::new(Vec::new()));
        let requests = asked.clone();
        let fetch: job_token::Fetch = Box::new(move |claims| {
            let body: Value = serde_json::from_str(&claims).unwrap();
            let mut token = AccessToken::with_api_key("key", "secret-secret-secret-secret-secret");
            if let Some(endpoint) = body.get("agentEndpoint") {
                token = token
                    .with_identity(body["identity"].as_str().unwrap())
                    .with_agent_endpoint_grants(serde_json::from_value(endpoint.clone()).unwrap());
            }
            if let Some(thread) = body.get("agentThread") {
                token =
                    token.with_agent_thread_grants(serde_json::from_value(thread.clone()).unwrap());
            }
            requests.lock().push(body);
            Box::pin(std::future::ready(Ok(JobToken {
                token: token.to_jwt().unwrap(),
                expires_at: 4_000_000_000,
            })))
        });
        let tokens = JobTokens::new(fetch, Arc::new(VirtualClock::new()))
            .with_thread(thread.map(str::to_owned));
        job_token::open(job.clone(), Arc::new(tokens));
        Self { job_grants: JobGrants { job, project: "wss://project.test".into() }, asked }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        job_token::close(&self.job_grants.job);
    }
}

#[tokio::test]
async fn rtc_storage_and_delegation_use_only_the_dispatched_thread() {
    let job = Job::new("AJ_named", Some("AT_one"));
    let job_grants = job.job_grants.clone();
    let thread = |id: &str| ControlTarget::ThreadId(id.into());
    assert!(refused(&job_grants.database("AT_other").await.unwrap_err()));
    assert!(job_grants.delegate(ENDPOINT, thread("AT_other")).await.is_err());
    assert!(job_grants.delegate(ENDPOINT, ControlTarget::DevScope("expert".into())).await.is_err());
    for flag in ["all", "list", "create", "delete"] {
        let mut grant = json!({"threadIds":["AT_one"]});
        grant[flag] = true.into();
        let request = TokenGrants {
            agent_thread: serde_json::from_value(grant).unwrap(),
            ..Default::default()
        };
        assert!(refused(&job_grants.thread(request).await.unwrap_err()));
    }
    assert!(job.asked.lock().is_empty());
    job_grants.database("AT_one").await.unwrap();
    job_grants.card(ENDPOINT).await.unwrap();
    job_grants.delegate(ENDPOINT, thread("AT_one")).await.unwrap();
    let endpoint = json!({"call":true,"agentName":"desk","deployment":"dev"});
    assert_eq!(
        *job.asked.lock(),
        vec![
            json!({"agentThread":{"threadIds":["AT_one"],"sql":true}}),
            json!({"identity":"delegate","agentEndpoint":endpoint}),
            json!({"identity":"delegate","agentEndpoint":endpoint,"agentThread":{"threadIds":["AT_one"],"read":true,"write":true}})
        ]
    );
    drop(job);
    assert!(refused(&job_grants.database("AT_one").await.unwrap_err()));
}

#[tokio::test]
async fn a_threadless_job_can_delegate_but_cannot_select_an_existing_thread_or_scope() {
    let job = Job::new("AJ_memory", None);
    let other = Job::new("AJ_other_memory", None);
    let job_grants = &job.job_grants;
    assert!(refused(&job_grants.database("AT_other").await.unwrap_err()));
    assert!(
        job_grants.delegate(ENDPOINT, ControlTarget::ThreadId("AT_other".into())).await.is_err()
    );
    assert!(job.asked.lock().is_empty());
    let scope = |job_grants: JobGrants, key: &'static str| async move {
        let grant =
            job_grants.delegate(ENDPOINT, ControlTarget::DevScope(key.into())).await.unwrap();
        let thread = grant.claims.agent_thread;
        assert!(thread.create && thread.read && thread.write);
        assert!(thread.thread_ids.is_empty() && !thread.all && !thread.sql);
        assert!(!thread.scope.is_empty() && thread.scope != key);
        thread.scope
    };
    let first = scope(job_grants.clone(), "billing").await;
    assert_eq!(first, scope(job_grants.clone(), "billing").await);
    assert_ne!(first, scope(job_grants.clone(), "office").await);
    assert_ne!(first, scope(other.job_grants.clone(), "billing").await);
}

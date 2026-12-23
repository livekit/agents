//! Immutable native resource configuration. Stable IDs never stand for credentials.

use lk_agents_abi::a2a::client::AgentClientError;

use serde_json::{Map, Value};

use super::{DELEGATE, Project, RemoteInteraction, protocol};

// Intentionally neither Debug nor serializable: a custom bearer or worker secret never
// reaches a snapshot, generated host record, diagnostic or endpoint-only credential registry.
#[derive(PartialEq, Eq)]
pub(super) struct Configuration {
    endpoint: String,
    credential: Credential,
}

#[derive(PartialEq, Eq)]
enum Credential {
    Anonymous,
    Custom(String),
    Project { project: Project, thread: Option<String> },
}

impl Configuration {
    pub(super) fn new(
        endpoint: &str,
        project: &Project,
        custom_token: Option<&str>,
        thread: Option<&str>,
    ) -> Result<Self, AgentClientError> {
        let credential = match custom_token {
            Some(token) => Credential::Custom(token.into()),
            None => match project.serving(endpoint)? {
                Some(mut project) => {
                    project.url = url::Url::parse(&project.url)
                        .map_err(|error| AgentClientError::InvalidInput(error.to_string()))?
                        .origin()
                        .ascii_serialization();
                    Credential::Project { project, thread: thread.map(str::to_owned) }
                }
                None => Credential::Anonymous,
            },
        };
        Ok(Self { endpoint: endpoint.into(), credential })
    }
}

pub(super) fn endpoint(value: &str) -> Result<String, AgentClientError> {
    let url = url::Url::parse(value)
        .map_err(|error| AgentClientError::InvalidInput(error.to_string()))?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err(AgentClientError::InvalidInput(
            "a remote endpoint must be an HTTP(S) URL without credentials or a fragment".into(),
        ));
    }
    // A trailing slash in a query is data, not a path separator.
    Ok(if url.query().is_some() {
        url.as_str().into()
    } else {
        url.as_str().trim_end_matches('/').into()
    })
}

pub(super) fn remote_id(endpoint: &str, id: Option<String>) -> Result<String, AgentClientError> {
    match id {
        Some(id) if id.trim().is_empty() => {
            Err(AgentClientError::InvalidInput("a remote agent id must be nonempty".into()))
        }
        Some(id) => Ok(id),
        None => Ok(endpoint.into()),
    }
}

impl lk_agents_abi::a2a::remote::RemoteConfiguration for RemoteInteraction {
    fn _core_remote_id(endpoint: String, id: Option<String>) -> Result<String, AgentClientError> {
        remote_id(&self::endpoint(&endpoint)?, id)
    }

    fn _core_delegation_chain(
        metadata: Map<String, Value>,
    ) -> Result<Vec<lk_agents_abi::a2a::remote::DelegationPartition>, AgentClientError> {
        lk_agents_core::delegation::remote::partition_chain(&metadata)
    }

    fn _core_delegation_tool(
        name: String,
        description: String,
    ) -> Result<lk_agents_abi::a2a::client::AgentCard, AgentClientError> {
        Ok(lk_agents_core::a2a::client::delegation_tool(name, description)?)
    }

    fn _core_cancel_tool(name: String) -> lk_agents_abi::a2a::client::AgentCard {
        lk_agents_core::a2a::client::cancel_tool(&name)
    }

    fn _core_dev_delegation(
        cx: lk_agents_abi::telemetry::Cx,
        endpoint: String,
        project_url: String,
        api_key: String,
        api_secret: String,
    ) -> bool {
        lk_agents_net::dev_token::Broker::for_job(&project_url, &api_key, &api_secret, cx.job())
            .is_some_and(|broker| broker.serves(&endpoint))
    }

    async fn _core_dev_card_token(
        cx: lk_agents_abi::telemetry::Cx,
        endpoint: String,
        project_url: String,
        api_key: String,
        api_secret: String,
    ) -> Result<Option<String>, AgentClientError> {
        let project = Project::new(project_url, api_key, api_secret, cx.job());
        let Some(broker) = project.serving(&endpoint)?.and_then(|p| p.broker) else {
            return Ok(None);
        };
        broker.card(&endpoint).await.map(Some).map_err(protocol)
    }

    fn _core_remote_token(
        endpoint: String,
        project_url: String,
        api_key: String,
        api_secret: String,
        token: Option<String>,
        thread_id: Option<String>,
    ) -> Result<Option<String>, AgentClientError> {
        use lk_agents_abi::a2a::auth::{AuthGrant, Credentials as CredentialsApi};

        if token.is_some() {
            return Ok(token);
        }
        let project = Project::new(project_url, api_key, api_secret, None);
        let Some(project) = project.serving(&endpoint)? else {
            return Ok(None);
        };
        if project.broker.is_some() {
            return Ok(None);
        }
        let credentials =
            lk_agents_net::a2a_auth::Credentials::new(project.api_key, project.api_secret);
        match thread_id.filter(|id| !id.is_empty()) {
            // An endpoint call alone grants no thread access.
            Some(thread_id) => credentials.thread_grant_token(
                AuthGrant {
                    thread_ids: vec![thread_id],
                    read: true,
                    write: true,
                    ..AuthGrant::default()
                },
                DELEGATE.into(),
                3600,
            ),
            // No thread to share: enough to read the card.
            None => credentials.project_token(DELEGATE.into(), 3600),
        }
        .map(Some)
        .map_err(protocol)
    }
}

#[cfg(test)]
#[path = "configuration_tests.rs"]
mod tests;

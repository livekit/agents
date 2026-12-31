//! Immutable native resource configuration. Stable IDs never stand for credentials.

use lk_agents_abi::a2a::client::AgentClientError;

// Intentionally neither Debug nor serializable: a custom bearer or worker secret never
// reaches a snapshot, generated host record, diagnostic or endpoint-only credential registry.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Configuration {
    endpoint: String,
    credential: Credential,
    pub(super) share_transcript: bool,
}

#[derive(Clone, PartialEq, Eq)]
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
        Ok(Self { endpoint: endpoint.into(), credential, share_transcript: true })
    }
}

/// The server's LiveKit project as the host passes it, with the base URL of the server's own
/// endpoints; empty values when there is none.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Project {
    pub(super) url: String,
    pub(super) api_key: String,
    pub(super) api_secret: String,
    pub(super) endpoints: String,
}

impl Project {
    /// The project the host passes, serving the endpoints of the server this process runs.
    pub(super) fn new(url: String, api_key: String, api_secret: String) -> Self {
        let endpoints =
            lk_agents_net::env::server_setting("LIVEKIT_AGENT_ENDPOINTS_URL").unwrap_or_default();
        Self { url, api_key, api_secret, endpoints }
    }

    /// The project with its URL as an HTTP origin, when `endpoint` is on that origin or is one
    /// of the server's own endpoints, wherever its listener is: the project's credentials sign
    /// for both, and the receiving endpoint authorizes the grant as it does any caller's.
    pub(super) fn serving(&self, endpoint: &str) -> Result<Option<Self>, AgentClientError> {
        let Project { url, api_key, api_secret, endpoints } = self;
        if api_key.is_empty() || api_secret.is_empty() {
            return Ok(None);
        }
        let destination = url::Url::parse(endpoint).map_err(super::protocol)?;
        let project = |url: url::Url| Project {
            url: url.to_string(),
            api_key: api_key.clone(),
            api_secret: api_secret.clone(),
            endpoints: endpoints.clone(),
        };
        if let Some(own) = http_url(endpoints)
            && own.origin() == destination.origin()
            && destination
                .path()
                .strip_prefix(own.path().trim_end_matches('/'))
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
        {
            return Ok(Some(project(own)));
        }
        match http_url(url) {
            Some(url) if url.origin() == destination.origin() => Ok(Some(project(url))),
            _ => Ok(None),
        }
    }
}

/// `value` as an HTTP(S) URL without credentials (`ws`/`wss` become `http`/`https`).
fn http_url(value: &str) -> Option<url::Url> {
    let mut url = url::Url::parse(value).ok()?;
    let scheme = match url.scheme() {
        "ws" | "http" => "http",
        "wss" | "https" => "https",
        _ => return None,
    };
    (url.set_scheme(scheme).is_ok() && url.username().is_empty() && url.password().is_none())
        .then_some(url)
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

#[cfg(test)]
#[path = "configuration_tests.rs"]
mod tests;

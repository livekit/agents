//! RTC thread and delegation grants issued by CreateJobToken.
use crate::job_token;
use lk_agents_abi::errors::{ApiError, ErrorKind};
use lk_agents_abi::telemetry::record::JobKey;

use lk_agents_abi::delegation::remote::ControlTarget;
use std::time::SystemTime;

use livekit_api::services::{TokenGrants, TokenProviderError};
use livekit_token::{AgentThreadGrants, Claims};
use serde_json::json;

pub fn refused(error: &TokenProviderError) -> bool {
    error.downcast_ref::<ApiError>().is_some_and(|e| e.error_kind == ErrorKind::Auth)
}

#[derive(Clone, PartialEq, Eq)]
pub struct JobGrants {
    job: JobKey,
    project: String,
}

impl JobGrants {
    pub fn for_job(project: &str, key: &str, secret: &str, job: Option<&JobKey>) -> Option<Self> {
        let job = job?;
        if project.is_empty()
            || !crate::token::uses_job_token(key, secret)
            || crate::job_identity::of(Some(job)).is_some_and(|identity| identity.fake)
        {
            return None;
        }
        Some(Self { project: project.into(), job: job.clone() })
    }

    pub async fn thread(&self, grants: TokenGrants) -> Result<String, TokenProviderError> {
        check_thread(&self.job, &grants.agent_thread)?;
        let claims = json!({"agentThread":grants.agent_thread});
        Ok(job_token::token(&self.job, &claims.to_string()).await?)
    }

    pub async fn database(&self, id: &str) -> Result<String, TokenProviderError> {
        self.thread(TokenGrants {
            agent_thread: AgentThreadGrants {
                thread_ids: vec![id.to_owned()],
                sql: true,
                ..Default::default()
            },
            ..Default::default()
        })
        .await
    }

    fn destination(&self, endpoint: &str) -> Result<(String, String), TokenProviderError> {
        let destination = url::Url::parse(endpoint)?;
        let mut project = url::Url::parse(&self.project)?;
        let scheme = match project.scheme() {
            "wss" | "https" => "https",
            "ws" | "http" => "http",
            _ => return Err("invalid LiveKit project URL".into()),
        };
        project.set_scheme(scheme).map_err(|_| "invalid project scheme")?;
        if !project.username().is_empty()
            || project.password().is_some()
            || destination.origin() != project.origin()
            || destination.query().is_some()
            || destination.fragment().is_some()
            || !destination.username().is_empty()
            || destination.password().is_some()
        {
            return Err("delegation requires an endpoint on this project".into());
        }
        let mut parts = destination.path().trim_start_matches('/').split('/');
        let (Some("agents"), Some(agent), Some(deployment), Some(path)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err("invalid agent endpoint".into());
        };
        if agent.is_empty() || deployment.is_empty() || path.is_empty() {
            return Err("invalid agent endpoint".into());
        }
        let decode = |segment: &str| -> Result<String, TokenProviderError> {
            Ok(percent_encoding::percent_decode_str(segment).decode_utf8()?.into_owned())
        };
        Ok((decode(agent)?, decode(deployment)?))
    }

    pub fn serves(&self, endpoint: &str) -> bool {
        self.destination(endpoint).is_ok()
    }

    pub async fn card(&self, endpoint: &str) -> Result<String, TokenProviderError> {
        let (agent, deployment) = self.destination(endpoint)?;
        job_delegate(&self.job, &agent, &deployment, None).await
    }

    pub async fn delegate(
        &self,
        endpoint: &str,
        target: ControlTarget,
    ) -> Result<DelegateGrant, TokenProviderError> {
        let (agent, deployment) = self.destination(endpoint)?;
        let mut grant = AgentThreadGrants { read: true, write: true, ..Default::default() };
        match &target {
            ControlTarget::ThreadId(id) => grant.thread_ids.push(id.clone()),
            ControlTarget::DevScope(scope) => {
                grant.scope = job_token::delegate_scope(&self.job, scope)?;
                grant.create = true;
            }
        }
        let token = job_delegate(&self.job, &agent, &deployment, Some(&grant)).await?;
        // Only accept the exact authority requested from the worker.
        let claims = Claims::from_unverified(&token)?;
        if claims.sub != "delegate"
            || claims.agent_thread != grant
            || !claims.agent_endpoint.call
            || claims.agent_endpoint.agent_name != agent
            || claims.agent_endpoint.deployment != if deployment == "_" { "" } else { &deployment }
        {
            return Err("worker returned different delegation grants".into());
        }
        Ok(DelegateGrant {
            token,
            endpoint: endpoint.into(),
            claims,
            job_grants: self.clone(),
            target,
        })
    }
}

fn check_thread(job: &JobKey, grant: &AgentThreadGrants) -> Result<(), ApiError> {
    if let Some(id) = job_token::assigned_thread(job)?
        && grant
            == &(AgentThreadGrants {
                thread_ids: vec![id],
                read: grant.read,
                write: grant.write,
                sql: grant.sql,
                ..Default::default()
            })
    {
        return Ok(());
    }
    Err(ApiError::new(ErrorKind::Auth, "RTC jobs can only access their assigned thread"))
}

async fn job_delegate(
    job: &JobKey,
    agent: &str,
    deployment: &str,
    grant: Option<&AgentThreadGrants>,
) -> Result<String, TokenProviderError> {
    let deployment = if deployment == "_" { "" } else { deployment };
    let mut claims = json!({
        "identity": "delegate",
        "agentEndpoint": {"call": true, "agentName": agent, "deployment": deployment}
    });
    if let Some(grant) = grant {
        if !grant.create {
            check_thread(job, grant)?;
        }
        claims["agentThread"] = json!(grant);
    }
    Ok(job_token::token(job, &claims.to_string()).await?)
}

/// Constructible only from a worker response, never from a host-supplied JWT.
pub struct DelegateGrant {
    job_grants: JobGrants,
    target: ControlTarget,
    pub(crate) token: String,
    pub(crate) endpoint: String,
    pub(crate) claims: Claims,
}

impl DelegateGrant {
    pub fn target(&self) -> &ControlTarget {
        &self.target
    }

    /// Refresh through the original token source before expiry.
    pub(crate) async fn renewal(&self) -> Result<Option<Self>, TokenProviderError> {
        let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_secs();
        if u64::try_from(self.claims.exp).is_ok_and(|exp| exp > now + 30) {
            return Ok(None);
        }
        self.job_grants.delegate(&self.endpoint, self.target.clone()).await.map(Some)
    }

    pub fn token(&self) -> &str {
        &self.token
    }
}

#[cfg(test)]
#[path = "dev_token_tests.rs"]
mod tests;

//! GENERATED FILE -- DO NOT EDIT.
//!
//! Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the
//! `#[host(class)]` and declared `#[host(proxy)]` traits of `lk-agents-abi`.
//!
//! The `evals` classes.

#![allow(clippy::too_many_arguments, reason = "a host signature takes the parameters it declares")]

use pyo3::prelude::*;

// Declared in rust/crates/lk-agents-abi/src/evals.rs.
type CoreJudgeRunnerImpl =
    <crate::generated::implementations::Selected as super::Implementations>::JudgeRunner;

/// Runs judges on one model.
#[pyclass(frozen, name = "_core_JudgeRunner", module = "livekit.agents._core")]
pub struct CoreJudgeRunner(pub(crate) ::std::sync::Arc<CoreJudgeRunnerImpl>);

#[pymethods]
impl CoreJudgeRunner {
    #[new]
    #[pyo3(signature = (llm, host))]
    fn new(
        py: Python<'_>,
        llm: Option<Bound<'_, PyAny>>,
        host: Bound<'_, PyAny>,
    ) -> PyResult<CoreJudgeRunner> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let llm =
            llm.map(|v| crate::generated::llm::LlmProxy::from_host(v.as_any())).transpose()?;
        let host = crate::generated::evals::EvaluationHostProxy::from_host(host.as_any())?;
        let out = crate::py_calls::detached(py, || {
            <CoreJudgeRunnerImpl as ::lk_agents_abi::evals::JudgeRunner>::new(&env, llm, host)
        });
        ::pyo3::PyResult::Ok(CoreJudgeRunner(::std::sync::Arc::new(out)))
    }

    /// Runs `judges` concurrently: their outcomes in judge order.
    #[pyo3(signature = (judges))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        judges: Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let judges = judges.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::records::evals::judge_spec_from_py(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let context = crate::py_calls::entered();
        let cx = crate::py_calls::entry_cx()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let out = <CoreJudgeRunnerImpl as ::lk_agents_abi::evals::JudgeRunner>::evaluate(
                &this, judges, context, cx,
            )
            .await;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    ::pyo3::types::PyList::new(
                        py,
                        out.into_iter()
                            .map(|x| crate::generated::records::evals::judge_outcome_to_py(py, x))
                            .collect::<PyResult<Vec<_>>>()?,
                    )?
                    .into_any(),
                    py,
                )
            })
        })
    }

    /// Whether `message` fulfills `intent`. A provider failure raises the provider's error.
    #[pyo3(signature = (intent, message))]
    fn judge_intent<'py>(
        &self,
        py: Python<'py>,
        intent: ::std::string::String,
        message: ::std::string::String,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let cx = crate::py_calls::entry_cx()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let out = <CoreJudgeRunnerImpl as ::lk_agents_abi::evals::JudgeRunner>::judge_intent(&this, intent, message, cx)
                .await.map_err(|e: ::lk_agents_abi::evals::IntentFailure| <::lk_agents_abi::evals::IntentFailure as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    crate::generated::records::evals::intent_judgment_to_py(py, out)?,
                    py,
                )
            })
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/evals.rs.
type EvaluationsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::Evaluations;

/// The aggregates of `result`'s verdicts.
#[pyfunction]
#[pyo3(signature = (result))]
pub fn _core_evaluation_score<'py>(
    py: Python<'py>,
    result: Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let result = crate::generated::records::evals::evaluation_result_from_py(result.as_any())?;
    let out = crate::py_calls::detached(py, || {
        <EvaluationsImpl as ::lk_agents_abi::evals::Evaluations>::score(result)
    });
    crate::generated::records::evals::evaluation_score_to_py(py, out)
}

/// `JudgmentResult.passed`: the verdict is pass.
#[pyfunction]
#[pyo3(signature = (judgment))]
pub fn _core_judgment_passed(py: Python<'_>, judgment: Bound<'_, PyAny>) -> PyResult<bool> {
    crate::py_calls::check_pid()?;
    let judgment = crate::generated::records::evals::judgment_result_from_py(judgment.as_any())?;
    let out = crate::py_calls::detached(py, || {
        <EvaluationsImpl as ::lk_agents_abi::evals::Evaluations>::judgment_passed(judgment)
    });
    ::pyo3::PyResult::Ok(out)
}

/// `JudgmentResult.failed`: the verdict is fail.
#[pyfunction]
#[pyo3(signature = (judgment))]
pub fn _core_judgment_failed(py: Python<'_>, judgment: Bound<'_, PyAny>) -> PyResult<bool> {
    crate::py_calls::check_pid()?;
    let judgment = crate::generated::records::evals::judgment_result_from_py(judgment.as_any())?;
    let out = crate::py_calls::detached(py, || {
        <EvaluationsImpl as ::lk_agents_abi::evals::Evaluations>::judgment_failed(judgment)
    });
    ::pyo3::PyResult::Ok(out)
}

/// `JudgmentResult.uncertain`: the verdict is maybe.
#[pyfunction]
#[pyo3(signature = (judgment))]
pub fn _core_judgment_uncertain(py: Python<'_>, judgment: Bound<'_, PyAny>) -> PyResult<bool> {
    crate::py_calls::check_pid()?;
    let judgment = crate::generated::records::evals::judgment_result_from_py(judgment.as_any())?;
    let out = crate::py_calls::detached(py, || {
        <EvaluationsImpl as ::lk_agents_abi::evals::Evaluations>::judgment_uncertain(judgment)
    });
    ::pyo3::PyResult::Ok(out)
}

// Declared in rust/crates/lk-agents-abi/src/evals.rs.

/// [`::lk_agents_abi::evals::EvaluationHost`] over a host `livekit.agents.evals._Evaluation`.
#[derive(Clone)]
pub struct EvaluationHostProxy {
    host: crate::py_objects::HostObject,
}

impl EvaluationHostProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::evals::EvaluationHost>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::evals::EvaluationHost>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::evals::EvaluationHost>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::evals::EvaluationHost>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::evals::EvaluationHost>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::evals::EvaluationHost>(obj)?.is_some() {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `EvaluationHost` is shared, never handed over to be owned",
            ));
        }
        Ok(::std::boxed::Box::new(Self::take(obj, None, true)?))
    }

    fn take(
        obj: &Bound<'_, PyAny>,
        context: ::std::option::Option<&::lk_agents_abi::utils::host_ref::HostRef>,
        owned: bool,
    ) -> PyResult<Self> {
        let host = match owned {
            true => crate::py_objects::HostObject::owned(obj),
            false => crate::py_objects::HostObject::weak(obj)?,
        };
        let _ = context;
        Ok(EvaluationHostProxy { host })
    }
}

impl ::lk_agents_abi::evals::EvaluationHost for EvaluationHostProxy {
    fn evaluate<'a>(
        &'a self,
        cx: &::lk_agents_abi::telemetry::Cx,
        evaluator: &::lk_agents_abi::HostRef,
        context: &::lk_agents_abi::invoke::CallContext,
    ) -> ::lk_agents_abi::BoxFuture<
        'a,
        ::std::result::Result<::lk_agents_abi::evals::Judgment, ::lk_agents_abi::errors::HostError>,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let evaluator_arg = ::std::clone::Clone::clone(evaluator);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "EvaluationHost.evaluate",
            context,
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [crate::py_objects::object_ref_to_py(py, evaluator_arg)?];
                Ok((
                    host.bind(py)?.getattr("evaluate")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(context).cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let out = (context.as_ref().map(|context| out.returned_context(py, context)).transpose().and_then(|context| crate::py_calls::returning(context, || crate::generated::records::evals::judgment_result_from_py(o.as_any())))).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }
}

impl crate::py_errors::HostException for ::lk_agents_abi::evals::IntentFailure {
    fn to_py_err(&self) -> ::pyo3::PyErr {
        match self {
            Self::Provider(inner) => crate::py_errors::HostException::to_py_err(inner),
            _ => ::pyo3::exceptions::PyAssertionError::new_err(::std::string::ToString::to_string(
                self,
            )),
        }
    }
}

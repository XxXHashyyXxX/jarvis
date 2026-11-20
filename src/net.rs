//! "Ping Claude", and if that fails, decide whose fault it is.

use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

const ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/models";
const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone)]
pub enum Route {
    /// Anthropic answered: use Claude.
    Claude,
    /// The user's own connection is broken. Ollama should fix it.
    NetworkDown { diagnosis: String },
    /// The internet works but Anthropic doesn't. Ollama answers, read-only.
    ClaudeDown { reason: String },
}

pub fn check() -> Route {
    match ping_anthropic() {
        Ok(()) => Route::Claude,
        Err(AnthropicErr::Server(reason)) => Route::ClaudeDown { reason },
        Err(AnthropicErr::Transport(err)) => match internet() {
            Internet::Ok => Route::ClaudeDown {
                reason: format!("the internet is reachable but api.anthropic.com is not ({err})"),
            },
            Internet::NoDns => Route::NetworkDown {
                diagnosis: format!(
                    "Raw IP connections work but DNS resolution fails. Anthropic error: {err}"
                ),
            },
            Internet::Down => Route::NetworkDown {
                diagnosis: format!(
                    "Neither DNS nor direct IP connections (1.1.1.1, 8.8.8.8, 9.9.9.9) work. Anthropic error: {err}"
                ),
            },
        },
    }
}

/// One-line summary for Ollama's `check_connectivity` tool.
pub fn describe() -> String {
    match check() {
        Route::Claude => "Internet OK, Claude reachable. Connection restored.".into(),
        Route::NetworkDown { diagnosis } => format!("Still offline: {diagnosis}"),
        Route::ClaudeDown { reason } => {
            format!("Internet OK, but Claude is unreachable: {reason}")
        }
    }
}

enum AnthropicErr {
    /// We reached Anthropic and it answered with a server error.
    Server(String),
    /// We couldn't reach Anthropic at all.
    Transport(String),
}

fn ping_anthropic() -> Result<(), AnthropicErr> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(TIMEOUT))
        .http_status_as_error(false)
        .build()
        .into();
    match agent.get(ANTHROPIC_URL).call() {
        // No API key, so expect a 401. Any non-5xx answer means the API is up.
        Ok(resp) => {
            let s = resp.status().as_u16();
            if s >= 500 {
                Err(AnthropicErr::Server(format!(
                    "Anthropic API returned HTTP {s}"
                )))
            } else {
                Ok(())
            }
        }
        Err(e) => Err(AnthropicErr::Transport(e.to_string())),
    }
}

enum Internet {
    Ok,
    NoDns,
    Down,
}

fn internet() -> Internet {
    let ip_ok = ["1.1.1.1:443", "8.8.8.8:53", "9.9.9.9:443"]
        .iter()
        .filter_map(|a| a.parse::<SocketAddr>().ok())
        .any(|a| TcpStream::connect_timeout(&a, Duration::from_secs(3)).is_ok());
    let dns_ok = ["example.com:443", "cloudflare.com:443"].iter().any(|h| {
        h.to_socket_addrs()
            .map(|mut i| i.next().is_some())
            .unwrap_or(false)
    });
    match (ip_ok, dns_ok) {
        (true, true) => Internet::Ok,
        (true, false) => Internet::NoDns,
        // DNS may answer from a local cache while nothing routes.
        (false, _) => Internet::Down,
    }
}

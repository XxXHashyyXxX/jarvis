//! Is the internet up? If not, why not?

use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

#[derive(Debug, Clone)]
pub enum Route {
    /// The connection works.
    Online,
    /// The user's own connection is broken. The model should try to fix it.
    NetworkDown { diagnosis: String },
}

pub fn check() -> Route {
    match internet() {
        Internet::Ok => Route::Online,
        Internet::NoDns => Route::NetworkDown {
            diagnosis: "Raw IP connections work but DNS resolution fails.".into(),
        },
        Internet::Down => Route::NetworkDown {
            diagnosis: "Neither DNS nor direct IP connections (1.1.1.1, 8.8.8.8, 9.9.9.9) work."
                .into(),
        },
    }
}

/// One-line summary for the model's `check_connectivity` tool.
pub fn describe() -> String {
    match check() {
        Route::Online => "Internet OK. Connection restored.".into(),
        Route::NetworkDown { diagnosis } => format!("Still offline: {diagnosis}"),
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

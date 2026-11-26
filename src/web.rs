//! Web access for the model: a DuckDuckGo search and a page fetcher that
//! turns HTML into plain text small enough for a 4B model's context.

use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;

const UA: &str = "Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0";
const MAX_BODY: u64 = 4 * 1024 * 1024;
/// Characters of page text returned per fetch_url call.
pub const PAGE_CHARS: usize = 5_000;
const MAX_RESULTS: usize = 6;

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .http_status_as_error(false)
        .user_agent(UA)
        .build()
        .into()
}

pub fn search(query: &str) -> String {
    let query = query.trim();
    if query.is_empty() {
        return "error: empty query".into();
    }
    let resp = agent()
        .post("https://html.duckduckgo.com/html/")
        .send_form([("q", query)]);
    let mut resp = match resp {
        Ok(r) => r,
        Err(e) => return format!("error: search failed: {e}"),
    };
    let status = resp.status().as_u16();
    let html = match resp.body_mut().with_config().limit(MAX_BODY).read_to_string() {
        Ok(s) => s,
        Err(e) => return format!("error: reading search results: {e}"),
    };
    let results = parse_ddg(&html);
    if results.is_empty() {
        return format!(
            "No results (HTTP {status}; the search engine may have rate-limited us). \
             Try different words, or fetch_url a site directly, e.g. \
             https://en.wikipedia.org/wiki/Special:Search?search=your+words"
        );
    }
    results
        .iter()
        .enumerate()
        .map(|(i, r)| format!("{}. {}\n   {}\n   {}", i + 1, r.title, r.url, r.snippet))
        .collect::<Vec<_>>()
        .join("\n")
}

struct Hit {
    title: String,
    url: String,
    snippet: String,
}

fn parse_ddg(html: &str) -> Vec<Hit> {
    static A: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)<a\s([^>]*)>(.*?)</a>").unwrap());
    static HREF: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"href="([^"]*)""#).unwrap());
    let mut hits: Vec<Hit> = Vec::new();
    for c in A.captures_iter(html) {
        let attrs = &c[1];
        let inner = inline_text(&c[2]);
        if attrs.contains("result__a") {
            let Some(href) = HREF.captures(attrs).map(|h| decode_entities(&h[1])) else {
                continue;
            };
            let url = real_url(&href);
            // Sponsored results go through DuckDuckGo's ad redirect.
            if url.contains("duckduckgo.com/y.js") || !url.starts_with("http") {
                continue;
            }
            hits.push(Hit {
                title: inner,
                url,
                snippet: String::new(),
            });
        } else if attrs.contains("result__snippet") {
            if let Some(last) = hits.last_mut() {
                if last.snippet.is_empty() {
                    last.snippet = inner;
                }
            }
        }
        if hits.len() > MAX_RESULTS {
            break;
        }
    }
    hits.truncate(MAX_RESULTS);
    hits
}

/// DuckDuckGo wraps result links as //duckduckgo.com/l/?uddg=<encoded url>&...
fn real_url(href: &str) -> String {
    if let Some(i) = href.find("uddg=") {
        let enc = href[i + 5..].split('&').next().unwrap_or("");
        return percent_decode(enc);
    }
    if let Some(rest) = href.strip_prefix("//") {
        return format!("https://{rest}");
    }
    href.to_string()
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                let hex = |c: u8| (c as char).to_digit(16);
                match (hex(b[i + 1]), hex(b[i + 2])) {
                    (Some(h), Some(l)) => {
                        out.push((h * 16 + l) as u8);
                        i += 3;
                        continue;
                    }
                    _ => out.push(b'%'),
                }
            }
            b'+' => out.push(b' '),
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Fetch a page as plain text, starting at character `offset`.
pub fn fetch(url: &str, offset: usize) -> String {
    let url = url.trim();
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return "error: only http(s) URLs can be fetched".into();
    }
    let mut resp = match agent().get(url).call() {
        Ok(r) => r,
        Err(e) => return format!("error: {e}"),
    };
    let status = resp.status().as_u16();
    let ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !(ctype.is_empty()
        || ctype.contains("text")
        || ctype.contains("json")
        || ctype.contains("xml"))
    {
        return format!("error: {url} is not a text page ({ctype})");
    }
    let body = match resp.body_mut().with_config().limit(MAX_BODY).read_to_string() {
        Ok(s) => s,
        Err(e) => return format!("error: reading {url}: {e}"),
    };
    let text = if ctype.contains("html") || body.trim_start().starts_with('<') {
        html_to_text(&body)
    } else {
        body
    };
    let chars: Vec<char> = text.chars().collect();
    if offset >= chars.len() {
        return format!("(HTTP {status}) no text at offset {offset}; the page has {} characters", chars.len());
    }
    let end = (offset + PAGE_CHARS).min(chars.len());
    let mut out = format!("(HTTP {status}) ");
    out.extend(&chars[offset..end]);
    if end < chars.len() {
        out += &format!(
            "\n[{} more characters; call fetch_url again with offset {end} to read on]",
            chars.len() - end
        );
    }
    out
}

pub fn html_to_text(html: &str) -> String {
    static DROP: LazyLock<Vec<Regex>> = LazyLock::new(|| {
        ["script", "style", "noscript", "svg", "head", "nav", "footer", "form"]
            .iter()
            .map(|t| Regex::new(&format!(r"(?is)<{t}\b[^>]*>.*?</{t}>")).unwrap())
            .collect()
    });
    static COMMENT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)<!--.*?-->").unwrap());
    static BREAK: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)<(br|/p|/div|/li|/h[1-6]|/tr|/section|/article|p|li|h[1-6])\b[^>]*>").unwrap()
    });
    let mut s = COMMENT.replace_all(html, "").into_owned();
    for re in DROP.iter() {
        s = re.replace_all(&s, " ").into_owned();
    }
    s = BREAK.replace_all(&s, "\n").into_owned();
    let s = inline_text_keep_lines(&s);
    // One line per block, no blank lines: every character costs context.
    let mut out = String::new();
    for line in s.lines() {
        let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !line.is_empty() {
            out += &line;
            out.push('\n');
        }
    }
    out.trim().to_string()
}

static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)<[^>]*>").unwrap());

/// Strip tags and entities, collapse whitespace to single spaces.
fn inline_text(s: &str) -> String {
    decode_entities(&TAG.replace_all(s, ""))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn inline_text_keep_lines(s: &str) -> String {
    decode_entities(&TAG.replace_all(s, " "))
}

fn decode_entities(s: &str) -> String {
    static ENT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);").unwrap());
    ENT.replace_all(s, |c: &regex::Captures| {
        let e = &c[1];
        let ch = if let Some(h) = e.strip_prefix("#x").or_else(|| e.strip_prefix("#X")) {
            u32::from_str_radix(h, 16).ok().and_then(char::from_u32)
        } else if let Some(d) = e.strip_prefix('#') {
            d.parse().ok().and_then(char::from_u32)
        } else {
            match e {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                "ndash" => Some('–'),
                "mdash" => Some('—'),
                "hellip" => Some('…'),
                _ => None,
            }
        };
        ch.map(String::from).unwrap_or_else(|| c[0].to_string())
    })
    .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddg_results() {
        let html = r#"<div><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&amp;rut=x">Example <b>Page</b></a>
        <a class="result__snippet" href="x">Some &amp; snippet</a></div>
        <a class="result__a" href="https://duckduckgo.com/y.js?ad=1">Ad</a>"#;
        let r = parse_ddg(html);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].url, "https://example.com/a?b=1");
        assert_eq!(r[0].title, "Example Page");
        assert_eq!(r[0].snippet, "Some & snippet");
    }

    #[test]
    fn html_text() {
        let t = html_to_text(
            "<html><head><title>x</title></head><body><script>var a=1;</script><h1>Hi</h1><p>One &amp; two</p><p>Three</p></body></html>",
        );
        assert_eq!(t, "Hi\nOne & two\nThree");
    }
}

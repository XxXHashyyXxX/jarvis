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

/// Approximate location from the public IP address, as text for the model.
pub fn location() -> String {
    match locate() {
        Ok((v, _)) => describe_location(&v).unwrap_or_default(),
        Err(e) => format!("error: couldn't look up the location ({e})"),
    }
}

/// The raw reply of the first IP-geolocation service that answers, and its
/// coordinates. Tries a few free services that need no API key.
fn locate() -> Result<(serde_json::Value, Option<(f64, f64)>), String> {
    let sources = [
        "https://ipinfo.io/json",
        "https://ipapi.co/json/",
        "http://ip-api.com/json/",
    ];
    let mut errors = Vec::new();
    for url in sources {
        let resp = agent().get(url).header("Accept", "application/json").call();
        let mut resp = match resp {
            Ok(r) => r,
            Err(e) => {
                errors.push(format!("{url}: {e}"));
                continue;
            }
        };
        let status = resp.status().as_u16();
        let v: serde_json::Value = match resp.body_mut().read_json() {
            Ok(v) => v,
            Err(e) => {
                errors.push(format!("{url}: HTTP {status}, {e}"));
                continue;
            }
        };
        if describe_location(&v).is_some() {
            let c = coords(&v);
            return Ok((v, c));
        }
        errors.push(format!("{url}: HTTP {status}, no location in reply"));
    }
    Err(errors.join("; "))
}

fn coords(v: &serde_json::Value) -> Option<(f64, f64)> {
    if let Some((a, b)) = v.get("loc").and_then(|l| l.as_str()).and_then(|l| l.split_once(',')) {
        return Some((a.trim().parse().ok()?, b.trim().parse().ok()?));
    }
    let lat = v.get("latitude").or_else(|| v.get("lat"))?.as_f64()?;
    let lon = v.get("longitude").or_else(|| v.get("lon"))?.as_f64()?;
    Some((lat, lon))
}

/// Normalise the three services' JSON into one line.
fn describe_location(v: &serde_json::Value) -> Option<String> {
    let get = |keys: &[&str]| {
        keys.iter()
            .find_map(|k| v.get(*k).and_then(|x| x.as_str()).filter(|s| !s.is_empty()))
            .map(String::from)
    };
    let city = get(&["city"])?;
    let region = get(&["region", "regionName"]);
    let country = get(&["country_name", "country"]);
    let mut parts = vec![city];
    parts.extend(region);
    parts.extend(country);
    let mut out = format!("Approximate location (from the public IP address): {}", parts.join(", "));
    let coords = get(&["loc"]).or_else(|| {
        let lat = v.get("latitude").or_else(|| v.get("lat"))?.as_f64()?;
        let lon = v.get("longitude").or_else(|| v.get("lon"))?.as_f64()?;
        Some(format!("{lat:.4},{lon:.4}"))
    });
    if let Some(c) = coords {
        out += &format!(". Coordinates: {c}");
    }
    if let Some(tz) = get(&["timezone"]) {
        out += &format!(". Time zone: {tz}");
    }
    if let Some(isp) = get(&["org", "isp"]) {
        out += &format!(". Network: {isp}");
    }
    out += ". IP geolocation is usually right about the city but can be off by tens of kilometres, and shows the VPN's location when one is on.";
    Some(out)
}

/// Current weather and a 3-day forecast from Open-Meteo (no API key).
/// `place` empty means "here", from the IP address.
pub fn weather(place: &str) -> String {
    let place = place.trim();
    let (label, lat, lon) = if place.is_empty() {
        match locate() {
            Ok((v, Some((lat, lon)))) => {
                let city = v.get("city").and_then(|c| c.as_str()).unwrap_or("your area");
                (format!("{city} (from your IP address)"), lat, lon)
            }
            Ok(_) => return "error: the location lookup gave no coordinates; ask for a place by name".into(),
            Err(e) => return format!("error: couldn't find your location ({e})"),
        }
    } else {
        match geocode(place) {
            Ok(x) => x,
            Err(e) => return format!("error: {e}"),
        }
    };
    let url = format!(
        "https://api.open-meteo.com/v1/forecast?latitude={lat:.4}&longitude={lon:.4}\
         &current=temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m\
         &daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,sunrise,sunset\
         &timezone=auto&forecast_days=3"
    );
    let v = match get_json(&url) {
        Ok(v) => v,
        Err(e) => return format!("error: weather service: {e}"),
    };
    format_weather(&label, &v).unwrap_or_else(|| "error: the weather service sent an unexpected reply".into())
}

fn get_json(url: &str) -> Result<serde_json::Value, String> {
    let mut resp = agent().get(url).call().map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let v: serde_json::Value = resp.body_mut().read_json().map_err(|e| e.to_string())?;
    if status >= 400 {
        return Err(format!(
            "HTTP {status}: {}",
            v.get("reason").and_then(|r| r.as_str()).unwrap_or("")
        ));
    }
    Ok(v)
}

fn geocode(place: &str) -> Result<(String, f64, f64), String> {
    // Open-Meteo's geocoder wants just the name: "Kraków", not "Kraków, Poland".
    let name = place.split(',').next().unwrap_or(place).trim();
    let mut url = String::from("https://geocoding-api.open-meteo.com/v1/search?count=1&language=en&name=");
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            url.push(b as char);
        } else {
            url += &format!("%{b:02X}");
        }
    }
    let v = get_json(&url)?;
    let r = v
        .get("results")
        .and_then(|r| r.get(0))
        .ok_or_else(|| format!("no place called \"{name}\" found"))?;
    let lat = r["latitude"].as_f64().ok_or("bad geocoding reply")?;
    let lon = r["longitude"].as_f64().ok_or("bad geocoding reply")?;
    let mut label = r["name"].as_str().unwrap_or(name).to_string();
    if let Some(c) = r["country"].as_str() {
        label += &format!(", {c}");
    }
    Ok((label, lat, lon))
}

fn format_weather(label: &str, v: &serde_json::Value) -> Option<String> {
    let c = v.get("current")?;
    let f = |x: &serde_json::Value| x.as_f64().unwrap_or(f64::NAN);
    let mut out = format!(
        "Weather for {label}. Now: {}, {:.0}°C (feels like {:.0}°C), humidity {:.0}%, wind {:.0} km/h, precipitation {:.1} mm.",
        weather_text(c["weather_code"].as_i64().unwrap_or(-1)),
        f(&c["temperature_2m"]),
        f(&c["apparent_temperature"]),
        f(&c["relative_humidity_2m"]),
        f(&c["wind_speed_10m"]),
        f(&c["precipitation"]),
    );
    let d = v.get("daily")?;
    let days = d["time"].as_array()?;
    for (i, day) in days.iter().enumerate() {
        let name = match i {
            0 => "Today".to_string(),
            1 => "Tomorrow".to_string(),
            _ => day.as_str().unwrap_or("").to_string(),
        };
        out += &format!(
            "\n{name}: {}, {:.0} to {:.0}°C, {:.0}% chance of precipitation",
            weather_text(d["weather_code"][i].as_i64().unwrap_or(-1)),
            f(&d["temperature_2m_min"][i]),
            f(&d["temperature_2m_max"][i]),
            f(&d["precipitation_probability_max"][i]),
        );
        if i == 0 {
            let hm = |x: &serde_json::Value| x.as_str().and_then(|s| s.split('T').nth(1)).unwrap_or("?").to_string();
            out += &format!(", sunrise {}, sunset {}", hm(&d["sunrise"][i]), hm(&d["sunset"][i]));
        }
        out.push('.');
    }
    Some(out)
}

/// WMO weather interpretation codes.
fn weather_text(code: i64) -> &'static str {
    match code {
        0 => "clear sky",
        1 => "mainly clear",
        2 => "partly cloudy",
        3 => "overcast",
        45 | 48 => "fog",
        51 | 53 | 55 => "drizzle",
        56 | 57 => "freezing drizzle",
        61 => "light rain",
        63 => "rain",
        65 => "heavy rain",
        66 | 67 => "freezing rain",
        71 => "light snow",
        73 => "snow",
        75 => "heavy snow",
        77 => "snow grains",
        80..=82 => "rain showers",
        85 | 86 => "snow showers",
        95 => "thunderstorm",
        96 | 99 => "thunderstorm with hail",
        _ => "unknown conditions",
    }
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
    fn location_formats() {
        let ipinfo = serde_json::json!({"city": "Kraków", "region": "Lesser Poland", "country": "PL", "loc": "50.0614,19.9366", "timezone": "Europe/Warsaw", "org": "AS5617 Orange Polska"});
        let d = describe_location(&ipinfo).unwrap();
        assert!(d.contains("Kraków, Lesser Poland, PL") && d.contains("50.0614,19.9366"));
        let ipapi = serde_json::json!({"city": "Kraków", "region": "Lesser Poland", "country_name": "Poland", "country": "PL", "latitude": 50.06, "longitude": 19.94});
        assert!(describe_location(&ipapi).unwrap().contains("Kraków, Lesser Poland, Poland"));
        let ipapicom = serde_json::json!({"status": "success", "city": "Kraków", "regionName": "Lesser Poland", "country": "Poland", "lat": 50.06, "lon": 19.94, "isp": "Orange"});
        assert!(describe_location(&ipapicom).unwrap().contains("Kraków, Lesser Poland, Poland"));
        assert!(describe_location(&serde_json::json!({"error": "rate limited"})).is_none());
    }

    #[test]
    fn weather_format() {
        let v = serde_json::json!({
            "current": {"temperature_2m": 3.4, "apparent_temperature": -0.6, "relative_humidity_2m": 81, "precipitation": 0.0, "weather_code": 3, "wind_speed_10m": 12.2},
            "daily": {"time": ["2026-11-26", "2026-11-27", "2026-11-28"], "weather_code": [3, 61, 71],
                      "temperature_2m_max": [5.1, 6.0, 1.2], "temperature_2m_min": [-1.0, 2.0, -3.4],
                      "precipitation_probability_max": [10, 80, 60],
                      "sunrise": ["2026-11-26T07:13", "x", "x"], "sunset": ["2026-11-26T15:44", "x", "x"]}
        });
        let t = format_weather("Kraków", &v).unwrap();
        assert!(t.contains("overcast, 3°C (feels like -1°C)"), "{t}");
        assert!(t.contains("Tomorrow: light rain, 2 to 6°C, 80%"), "{t}");
        assert!(t.contains("sunset 15:44"), "{t}");
        assert_eq!(coords(&serde_json::json!({"loc": "50.06,19.94"})), Some((50.06, 19.94)));
    }

    #[test]
    fn html_text() {
        let t = html_to_text(
            "<html><head><title>x</title></head><body><script>var a=1;</script><h1>Hi</h1><p>One &amp; two</p><p>Three</p></body></html>",
        );
        assert_eq!(t, "Hi\nOne & two\nThree");
    }
}

//! Timers and reminders. Stored in a JSON file so they survive restarts;
//! `main` checks for due ones a few times a second and speaks them.
//! Only Jarvis itself writes the file (the sandbox blocks the model's shell).

use std::fs;
use std::path::Path;

use chrono::{DateTime, Duration, FixedOffset, Local, NaiveDate, NaiveDateTime, NaiveTime, TimeZone};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Reminder {
    pub id: u32,
    #[serde(with = "rfc3339")]
    pub due: DateTime<FixedOffset>,
    /// What to say; empty for a plain timer.
    pub message: String,
}

mod rfc3339 {
    use chrono::{DateTime, FixedOffset};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(d: &DateTime<FixedOffset>, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&d.to_rfc3339())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<DateTime<FixedOffset>, D::Error> {
        let s = String::deserialize(d)?;
        DateTime::parse_from_rfc3339(&s).map_err(serde::de::Error::custom)
    }
}

fn load(path: &Path) -> Vec<Reminder> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save(path: &Path, list: &[Reminder]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, serde_json::to_string_pretty(list).unwrap_or_else(|_| "[]".into()))?;
    fs::rename(&tmp, path)
}

/// When a reminder is due, from either a delay in minutes or a clock time
/// ("17:30", "tomorrow 8:00", "2026-12-01 09:15").
pub fn parse_due(minutes: Option<f64>, at: &str, now: DateTime<Local>) -> Result<DateTime<Local>, String> {
    let at = at.trim().to_lowercase();
    if !at.is_empty() {
        let (day, time) = match at.strip_prefix("tomorrow") {
            Some(rest) => (Some(now.date_naive() + Duration::days(1)), rest.trim().to_string()),
            None => (None, at.clone()),
        };
        // Full date and time.
        for f in ["%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%d.%m.%Y %H:%M"] {
            if let Ok(dt) = NaiveDateTime::parse_from_str(&time, f) {
                return local(dt).filter(|d| *d > now).ok_or_else(|| format!("{at} is in the past"));
            }
        }
        let t = ["%H:%M", "%H:%M:%S", "%H.%M", "%I:%M %p", "%I:%M%p"]
            .iter()
            .find_map(|f| NaiveTime::parse_from_str(&time, f).ok())
            .or_else(|| hour_only(&time))
            .ok_or_else(|| format!("couldn't read the time \"{at}\"; use HH:MM, \"tomorrow HH:MM\" or YYYY-MM-DD HH:MM"))?;
        let mut date: NaiveDate = day.unwrap_or(now.date_naive());
        let mut due = local(date.and_time(t)).ok_or("invalid local time")?;
        if due <= now && day.is_none() {
            // "at 7:00" when it's already 9:00 means tomorrow.
            date += Duration::days(1);
            due = local(date.and_time(t)).ok_or("invalid local time")?;
        }
        return Ok(due);
    }
    match minutes {
        Some(m) if m > 0.0 && m < 60.0 * 24.0 * 366.0 => {
            Ok(now + Duration::milliseconds((m * 60_000.0) as i64))
        }
        Some(_) => Err("minutes must be positive".into()),
        None => Err("give either minutes (a delay) or at (a clock time)".into()),
    }
}

/// "7", "19", "7 pm", "7am"
fn hour_only(s: &str) -> Option<NaiveTime> {
    let s = s.replace(' ', "");
    let (num, pm) = if let Some(n) = s.strip_suffix("pm") {
        (n, Some(true))
    } else if let Some(n) = s.strip_suffix("am") {
        (n, Some(false))
    } else {
        (s.as_str(), None)
    };
    let h: u32 = num.parse().ok()?;
    let h = match pm {
        Some(true) if (1..=11).contains(&h) => h + 12,
        Some(false) if h == 12 => 0,
        Some(_) if !(1..=12).contains(&h) => return None,
        _ => h,
    };
    NaiveTime::from_hms_opt(h, 0, 0)
}

fn local(dt: NaiveDateTime) -> Option<DateTime<Local>> {
    Local.from_local_datetime(&dt).earliest()
}

pub fn add(path: &Path, due: DateTime<Local>, message: &str) -> Result<Reminder, String> {
    let mut list = load(path);
    let id = list.iter().map(|r| r.id).max().unwrap_or(0) + 1;
    let r = Reminder {
        id,
        due: due.fixed_offset(),
        message: message.trim().to_string(),
    };
    list.push(r.clone());
    list.sort_by_key(|r| r.due);
    save(path, &list).map_err(|e| e.to_string())?;
    Ok(r)
}

pub fn list(path: &Path) -> Vec<Reminder> {
    load(path)
}

pub fn cancel(path: &Path, id: u32) -> Result<Reminder, String> {
    let mut list = load(path);
    let i = list
        .iter()
        .position(|r| r.id == id)
        .ok_or_else(|| format!("no reminder #{id}"))?;
    let r = list.remove(i);
    save(path, &list).map_err(|e| e.to_string())?;
    Ok(r)
}

/// Remove and return everything that's due.
pub fn take_due(path: &Path) -> Vec<Reminder> {
    if !path.exists() {
        return Vec::new();
    }
    let now = Local::now().fixed_offset();
    let (due, rest): (Vec<_>, Vec<_>) = load(path).into_iter().partition(|r| r.due <= now);
    if !due.is_empty() {
        let _ = save(path, &rest);
    }
    due
}

/// "17:25 today (in 20 minutes)"
pub fn describe_due(due: DateTime<FixedOffset>) -> String {
    let now = Local::now().fixed_offset();
    let day = if due.date_naive() == now.date_naive() {
        "today".to_string()
    } else if due.date_naive() == now.date_naive() + Duration::days(1) {
        "tomorrow".to_string()
    } else {
        due.format("%A %Y-%m-%d").to_string()
    };
    let mins = (due - now).num_seconds().max(0) as f64 / 60.0;
    let rel = if mins < 1.0 {
        format!("in {} seconds", (mins * 60.0).round() as i64)
    } else if mins < 120.0 {
        format!("in {} minutes", mins.round() as i64)
    } else {
        format!("in about {:.1} hours", mins / 60.0)
    };
    format!("{} {day} ({rel})", due.format("%H:%M"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn due_times() {
        let now = Local.with_ymd_and_hms(2026, 11, 26, 17, 0, 0).unwrap();
        assert_eq!(parse_due(Some(20.0), "", now).unwrap(), now + Duration::minutes(20));
        let d = parse_due(None, "17:30", now).unwrap();
        assert_eq!((d.date_naive().to_string(), d.time().to_string()), ("2026-11-26".into(), "17:30:00".into()));
        let d = parse_due(None, "07:00", now).unwrap();
        assert_eq!(d.date_naive().to_string(), "2026-11-27");
        let d = parse_due(None, "tomorrow 8:15", now).unwrap();
        assert_eq!((d.date_naive().to_string(), d.time().to_string()), ("2026-11-27".into(), "08:15:00".into()));
        assert!(parse_due(None, "2026-12-01 09:00", now).is_ok());
        assert_eq!(parse_due(None, "7 pm", now).unwrap().time().to_string(), "19:00:00");
        assert_eq!(parse_due(None, "7:30 pm", now).unwrap().time().to_string(), "19:30:00");
        assert!(parse_due(None, "2026-01-01 09:00", now).is_err());
        assert!(parse_due(None, "", now).is_err());
    }

    #[test]
    fn store() {
        let dir = std::env::temp_dir().join(format!("jarvis-rem-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("reminders.json");
        let past = Local::now() - Duration::seconds(5);
        let a = add(&p, past, "pizza").unwrap();
        let b = add(&p, Local::now() + Duration::hours(1), "call mum").unwrap();
        assert_eq!(list(&p).len(), 2);
        let due = take_due(&p);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].id, a.id);
        cancel(&p, b.id).unwrap();
        assert!(list(&p).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}

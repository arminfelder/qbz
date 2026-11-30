//! Per-user binding of the Recommendations settings store
//! (`qbz_app::settings::reco_prefs`). Bound on every session activation in
//! `auth_qt::bind_per_user_stores`, dropped on logout.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use qbz_app::settings::reco_prefs::RecoPrefsStore;
use qbz_app::taste::prefs::RecoPrefs;

static USER_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

pub fn init_for_user(base_dir: &Path) {
    if let Ok(mut guard) = USER_DIR.lock() {
        *guard = Some(base_dir.to_path_buf());
    }
}

pub fn teardown() {
    if let Ok(mut guard) = USER_DIR.lock() {
        *guard = None;
    }
}

fn store() -> Option<RecoPrefsStore> {
    let dir = USER_DIR.lock().ok()?.clone()?;
    RecoPrefsStore::new_at(&dir)
        .map_err(|e| log::warn!("[qbz-qt] recommendation settings open failed: {e}"))
        .ok()
}

/// Defaults while no session is bound.
pub fn load() -> RecoPrefs {
    store().map(|s| s.load()).unwrap_or_default()
}

/// Read, change, normalize and store. Returns the stored value.
pub fn update(change: impl FnOnce(&mut RecoPrefs)) -> Result<RecoPrefs, String> {
    let store = store().ok_or_else(|| "No active session".to_string())?;
    let mut prefs = store.load();
    change(&mut prefs);
    store.save(&prefs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test: the binding is process-global, so parallel tests would race.
    #[test]
    fn binding_lifecycle() {
        teardown();
        assert_eq!(load(), RecoPrefs::default());
        assert!(update(|p| p.familiar_percent = 10).is_err());

        let dir = tempfile::tempdir().unwrap();
        init_for_user(dir.path());
        let saved = update(|p| p.familiar_percent = 45).unwrap();
        assert_eq!(saved.familiar_percent, 45);
        assert_eq!(load().familiar_percent, 45);

        teardown();
        assert_eq!(load(), RecoPrefs::default());
    }
}

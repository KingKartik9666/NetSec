//! Progress shared between the worker thread and the window.
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Stage {
    #[default]
    Preparing,
    Downloading,
    Verifying,
    Unpacking,
    Checking,
    Replacing,
    Finishing,
    Removing,
}

impl Stage {
    pub fn label(self) -> &'static str {
        match self {
            Stage::Preparing => "Getting ready",
            Stage::Downloading => "Downloading NetSec",
            Stage::Verifying => "Checking the download",
            Stage::Unpacking => "Unpacking",
            Stage::Checking => "Checking every file",
            Stage::Replacing => "Replacing the previous version",
            Stage::Finishing => "Adding shortcuts",
            Stage::Removing => "Removing NetSec",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Status {
    pub stage: Stage,
    pub done: u64,
    pub total: u64,
    /// Bytes per second (downloads only).
    pub speed: f64,
    pub eta: Option<u64>,
    /// A passing remark, such as a retry countdown.
    pub note: String,
}

struct Inner {
    status: Mutex<Status>,
    cancel: AtomicBool,
    notify: Box<dyn Fn() + Send + Sync>,
    last: Mutex<Instant>,
}

/// One install or uninstall run. Cloning shares it.
#[derive(Clone)]
pub struct Job(Arc<Inner>);

impl Job {
    pub fn new(notify: impl Fn() + Send + Sync + 'static) -> Self {
        Self(Arc::new(Inner { status: Mutex::new(Status::default()), cancel: AtomicBool::new(false), notify: Box::new(notify), last: Mutex::new(Instant::now()) }))
    }

    /// A job nobody watches (tests, quiet uninstall).
    pub fn detached() -> Self {
        Self::new(|| {})
    }

    pub fn cancel(&self) {
        self.0.cancel.store(true, Ordering::Release);
        (self.0.notify)();
    }

    pub fn cancelled(&self) -> bool {
        self.0.cancel.load(Ordering::Acquire)
    }

    pub fn status(&self) -> Status {
        self.0.status.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Updates the status; repaints the window at most about 30 times a second, and at once on a stage change.
    pub fn progress(&self, update: impl FnOnce(&mut Status)) {
        let stage_changed = {
            let mut status = self.0.status.lock().unwrap_or_else(|e| e.into_inner());
            let before = status.stage;
            update(&mut status);
            status.stage != before
        };
        let mut last = self.0.last.lock().unwrap_or_else(|e| e.into_inner());
        if stage_changed || last.elapsed() >= Duration::from_millis(33) {
            *last = Instant::now();
            drop(last);
            (self.0.notify)();
        }
    }

    pub fn stage(&self, stage: Stage, total: u64) {
        self.progress(|s| {
            s.stage = stage;
            s.done = 0;
            s.total = total;
            s.speed = 0.0;
            s.eta = None;
            s.note.clear();
        });
    }
}

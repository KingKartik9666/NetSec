//! Runs runtime work off the UI thread and hands results back to the screens.
use netsec_runtime::application::Application;
use std::sync::{Arc,mpsc};

/// The loaded runtime plus the executor its jobs and chat turns run on.
#[derive(Clone)]
pub struct Bridge{pub app:Arc<Application>,rt:Arc<tokio::runtime::Runtime>}

/// The pending result of one background call. `poll` yields it once.
pub struct Task<T>{rx:mpsc::Receiver<T>}
impl<T> Task<T>{
    pub fn poll(&mut self)->Option<T>{self.rx.try_recv().ok()}
}

impl Bridge{
    pub fn new(app:Arc<Application>,rt:Arc<tokio::runtime::Runtime>)->Self{Self{app,rt}}

    /// Runs `work` on the runtime's blocking pool (inside its tokio context, so jobs can be queued) and repaints
    /// the window when it finishes.
    pub fn call<T:Send+'static>(&self,ctx:&egui::Context,work:impl FnOnce(&Arc<Application>)->T+Send+'static)->Task<T>{
        let (tx,rx)=mpsc::channel();let app=self.app.clone();let ctx=ctx.clone();
        self.rt.spawn_blocking(move||{let out=work(&app);let _=tx.send(out);ctx.request_repaint();});
        Task{rx}
    }

    /// Runs `work` now on the calling thread inside the runtime context (for quick calls that queue async work).
    pub fn now<T>(&self,work:impl FnOnce(&Arc<Application>)->T)->T{let _guard=self.rt.enter();work(&self.app)}
}

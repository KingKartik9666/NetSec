//! Pure, UI-free rules ported from the React renderer's sources, each with the tests ported from its `web/tests`
//! suite. NetSec 0.7 removed that renderer (it stays in the Git history); these ports and their tests replace it.
pub mod analysis;
pub mod chat;
pub mod format;
pub mod live;

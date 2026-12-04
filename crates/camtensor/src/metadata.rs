//! Metadata hub: fan-out of published model results to in-process
//! receivers, WebSocket clients and MQTT.
//!
//! Publishing never blocks: messages go into a bounded broadcast ring and
//! every subscriber reads at its own pace. A subscriber that falls more than
//! `metadata.queue` messages behind skips the oldest ones (counted in
//! `EngineStats::metadata.dropped`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::RwLock;
use tokio::sync::broadcast;

use camtensor_core::{Coords, Error, MetadataMessage, Result};

use crate::stats::MetadataStats;

/// A message delivered to metadata subscribers.
#[derive(Debug)]
pub struct Published {
    /// Stream id.
    pub stream: Arc<str>,
    /// The message.
    pub message: MetadataMessage,
    /// The message as compact JSON (serialised once for every subscriber).
    pub json: Arc<str>,
}

/// Options of [`crate::Engine::publish_with`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PublishOptions {
    /// Coordinate system of the boxes and keypoints (default: tensor pixels).
    pub coords: Coords,
    /// Free-form data copied to the message's `extra` field.
    pub extra: serde_json::Value,
}

pub(crate) struct MetadataHub {
    tx: RwLock<Option<broadcast::Sender<Arc<Published>>>>,
    published: AtomicU64,
    dropped: Arc<AtomicU64>,
}

impl MetadataHub {
    pub(crate) fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity.max(1));
        Self {
            tx: RwLock::new(Some(tx)),
            published: AtomicU64::new(0),
            dropped: Arc::new(AtomicU64::new(0)),
        }
    }

    pub(crate) fn publish(&self, message: MetadataMessage) -> Result<()> {
        // Same rule as configured stream ids: the id ends up in MQTT
        // topics and URLs (no `+`, `#`, NUL or control characters).
        camtensor_core::config::validate_stream_id(&message.stream)
            .map_err(|e| Error::config(format!("publish: {e}")))?;
        let guard = self.tx.read();
        let tx = guard.as_ref().ok_or(Error::Closed)?;
        self.published.fetch_add(1, Ordering::Relaxed);
        // Nobody listening: skip serialisation.
        if tx.receiver_count() == 0 {
            return Ok(());
        }
        let json: Arc<str> = Arc::from(message.to_json());
        let p = Published { stream: Arc::from(message.stream.as_str()), message, json };
        // Err only means every receiver went away in the meantime.
        let _ = tx.send(Arc::new(p));
        Ok(())
    }

    pub(crate) fn subscribe(
        &self,
        streams: Option<Vec<String>>,
        rt: tokio::runtime::Handle,
    ) -> MetadataReceiver {
        let rx = match self.tx.read().as_ref() {
            Some(tx) => tx.subscribe(),
            // Closed engine: a receiver that reports `Closed` right away.
            None => broadcast::channel(1).0.subscribe(),
        };
        MetadataReceiver { rx, streams, dropped: self.dropped.clone(), lost: 0, rt }
    }

    pub(crate) fn stats(&self) -> MetadataStats {
        MetadataStats {
            published: self.published.load(Ordering::Relaxed),
            subscribers: self.tx.read().as_ref().map_or(0, |t| t.receiver_count()),
            dropped: self.dropped.load(Ordering::Relaxed),
        }
    }

    /// Wakes every receiver with `Closed`.
    pub(crate) fn close(&self) {
        self.tx.write().take();
    }
}

/// Receives published metadata messages, optionally for some streams only.
///
/// Obtained from [`crate::Engine::subscribe_metadata`]. Use [`recv`] from
/// async code, [`recv_timeout`] from plain threads.
///
/// [`recv`]: MetadataReceiver::recv
/// [`recv_timeout`]: MetadataReceiver::recv_timeout
pub struct MetadataReceiver {
    rx: broadcast::Receiver<Arc<Published>>,
    streams: Option<Vec<String>>,
    dropped: Arc<AtomicU64>,
    lost: u64,
    rt: tokio::runtime::Handle,
}

impl std::fmt::Debug for MetadataReceiver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetadataReceiver")
            .field("streams", &self.streams)
            .field("lost", &self.lost)
            .finish_non_exhaustive()
    }
}

impl MetadataReceiver {
    fn wanted(&self, p: &Published) -> bool {
        self.streams.as_ref().is_none_or(|s| s.iter().any(|x| **x == *p.stream))
    }

    fn lag(&mut self, n: u64) {
        self.lost += n;
        self.dropped.fetch_add(n, Ordering::Relaxed);
    }

    /// Waits for the next message. Messages missed because this receiver
    /// was too slow are skipped (see [`MetadataReceiver::lost`]). Fails with
    /// [`Error::Closed`] when the engine shuts down.
    pub async fn recv(&mut self) -> Result<Arc<Published>> {
        loop {
            match self.rx.recv().await {
                Ok(p) if self.wanted(&p) => return Ok(p),
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(n)) => self.lag(n),
                Err(broadcast::error::RecvError::Closed) => return Err(Error::Closed),
            }
        }
    }

    /// Blocking [`MetadataReceiver::recv`] with an optional timeout
    /// ([`Error::Timeout`]). Must not be called from async code.
    pub fn recv_timeout(&mut self, timeout: Option<Duration>) -> Result<Arc<Published>> {
        let rt = self.rt.clone();
        rt.block_on(async {
            match timeout {
                Some(d) => {
                    tokio::time::timeout(d, self.recv()).await.map_err(|_| Error::Timeout)?
                }
                None => self.recv().await,
            }
        })
    }

    /// Returns the next message if one is queued.
    pub fn try_recv(&mut self) -> Result<Option<Arc<Published>>> {
        loop {
            match self.rx.try_recv() {
                Ok(p) if self.wanted(&p) => return Ok(Some(p)),
                Ok(_) => {}
                Err(broadcast::error::TryRecvError::Empty) => return Ok(None),
                Err(broadcast::error::TryRecvError::Lagged(n)) => self.lag(n),
                Err(broadcast::error::TryRecvError::Closed) => return Err(Error::Closed),
            }
        }
    }

    /// Messages this receiver skipped because it fell behind.
    pub fn lost(&self) -> u64 {
        self.lost
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use camtensor_core::{Affine2, Detection, FrameMeta};

    fn meta(stream: &str, seq: u64) -> FrameMeta {
        FrameMeta {
            stream_id: Arc::from(stream),
            seq,
            pts: 0,
            keyframe: false,
            src_width: 100,
            src_height: 100,
            transform: Affine2::IDENTITY,
            capture_time_ns: None,
            rtp_timestamp: None,
            recv_time_ns: 0,
            ready_time_ns: 0,
            dropped_since_last: 0,
        }
    }

    fn msg(stream: &str, seq: u64) -> MetadataMessage {
        let d = Detection { bbox: [0.0, 0.0, 10.0, 10.0], ..Default::default() };
        MetadataMessage::from_frame(&meta(stream, seq), &[d], Coords::Tensor).unwrap()
    }

    #[test]
    fn fan_out_filter_and_lag() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let hub = MetadataHub::new(4);
        hub.publish(msg("a", 0)).unwrap(); // nobody listens: dropped silently
        let mut all = hub.subscribe(None, rt.handle().clone());
        let mut only_b = hub.subscribe(Some(vec!["b".into()]), rt.handle().clone());
        for i in 1..=3 {
            hub.publish(msg("a", i)).unwrap();
        }
        hub.publish(msg("b", 4)).unwrap();
        assert_eq!(all.try_recv().unwrap().unwrap().message.seq, 1);
        let b = only_b.recv_timeout(Some(Duration::from_secs(1))).unwrap();
        assert_eq!((&*b.stream, b.message.seq), ("b", 4));
        assert!(b.json.contains("\"stream\":\"b\""));
        assert!(matches!(
            only_b.recv_timeout(Some(Duration::from_millis(20))),
            Err(Error::Timeout)
        ));
        // Overflow the ring: the slow receiver skips the oldest messages.
        for i in 5..15 {
            hub.publish(msg("a", i)).unwrap();
        }
        let next = all.try_recv().unwrap().unwrap();
        assert_eq!(next.message.seq, 11);
        assert_eq!(all.lost(), 9);
        let st = hub.stats();
        assert_eq!((st.published, st.subscribers), (15, 2));
        assert!(st.dropped >= 9);
        assert!(hub.publish(msg("", 0)).is_err());
        // Ids that would break MQTT topics are rejected like in the config.
        for bad in ["a+b", "a#", "a\0b", "a\nb", "a b", "x".repeat(129).as_str()] {
            let mut m = msg("a", 0);
            m.stream = bad.into();
            assert!(hub.publish(m).is_err(), "{bad:?}");
        }
        hub.close();
        while let Ok(Some(_)) = all.try_recv() {}
        assert!(matches!(all.try_recv(), Err(Error::Closed)));
        assert!(matches!(hub.publish(msg("a", 99)), Err(Error::Closed)));
    }
}

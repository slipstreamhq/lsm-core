//! Zero-atomic, cancel-safe shard-local oneshot channel for intra-shard write
//! coalescing and single-flight flush waiter coordination.

use alloc::rc::Rc;
use core::{
    cell::RefCell,
    future::Future,
    pin::Pin,
    task::{Context, Poll, Waker},
};

enum OneshotState<T> {
    Empty { waker: Option<Waker> },
    Sent(T),
    Closed,
}

pub(crate) struct LocalOneshotSender<T> {
    state: Rc<RefCell<OneshotState<T>>>,
    completed: bool,
}

impl<T> LocalOneshotSender<T> {
    pub(crate) fn channel() -> (Self, LocalOneshotReceiver<T>) {
        let state = Rc::new(RefCell::new(OneshotState::Empty { waker: None }));
        (
            Self {
                state: Rc::clone(&state),
                completed: false,
            },
            LocalOneshotReceiver { state },
        )
    }

    pub(crate) fn send(mut self, value: T) -> Result<(), T> {
        self.completed = true;
        let outcome = {
            let mut guard = self.state.borrow_mut();
            match core::mem::replace(&mut *guard, OneshotState::Closed) {
                OneshotState::Empty { waker } => {
                    *guard = OneshotState::Sent(value);
                    Ok(waker)
                }
                OneshotState::Closed => Err(value),
                OneshotState::Sent(existing) => {
                    *guard = OneshotState::Sent(existing);
                    Err(value)
                }
            }
        };
        match outcome {
            Ok(Some(waker)) => {
                waker.wake();
                Ok(())
            }
            Ok(None) => Ok(()),
            Err(value) => Err(value),
        }
    }
}

impl<T> Drop for LocalOneshotSender<T> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let waker = {
            let mut guard = self.state.borrow_mut();
            match core::mem::replace(&mut *guard, OneshotState::Closed) {
                OneshotState::Empty { waker } => waker,
                OneshotState::Closed => None,
                OneshotState::Sent(val) => {
                    *guard = OneshotState::Sent(val);
                    None
                }
            }
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

pub(crate) struct LocalOneshotReceiver<T> {
    state: Rc<RefCell<OneshotState<T>>>,
}

impl<T> Unpin for LocalOneshotReceiver<T> {}

impl<T> Future for LocalOneshotReceiver<T> {
    type Output = Result<T, ()>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.state.borrow_mut();
        match &mut *guard {
            OneshotState::Empty { waker } => {
                if waker.as_ref().is_none_or(|w| !w.will_wake(cx.waker())) {
                    *waker = Some(cx.waker().clone());
                }
                Poll::Pending
            }
            OneshotState::Closed => Poll::Ready(Err(())),
            OneshotState::Sent(_) => {
                let prev = core::mem::replace(&mut *guard, OneshotState::Closed);
                match prev {
                    OneshotState::Sent(val) => Poll::Ready(Ok(val)),
                    _ => unreachable!(),
                }
            }
        }
    }
}

impl<T> Drop for LocalOneshotReceiver<T> {
    fn drop(&mut self) {
        let mut guard = self.state.borrow_mut();
        *guard = OneshotState::Closed;
    }
}

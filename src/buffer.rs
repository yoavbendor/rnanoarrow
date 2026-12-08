// Licensed under the Apache License, Version 2.0.

//! Zero-copy buffers for Apache Arrow on 100% stable Rust.
//!
//! Buffers allocated by this crate ([`Vec64`], [`Buffer64::from_bytes`], builders) start on a
//! 64-byte boundary. A [`Buffer64`] can also view memory it did not allocate: a buffer imported
//! from C keeps the producer's alignment, and [`Buffer64::slice_bytes`] (used by the zero-copy IPC
//! reader) starts wherever the slice starts. Use [`Buffer64::is_aligned_64`] to check.

use std::alloc::{alloc, alloc_zeroed, dealloc, handle_alloc_error, realloc, Layout};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::slice;
use std::sync::Arc;

/// Apache Arrow SIMD & IPC buffer alignment (64 bytes).
pub const ARROW_ALIGNMENT: usize = 64;

/// Marker trait for Plain-Old-Data primitive types safe for zero-copy Arrow buffers.
///
/// # Safety
/// Implementors must have no padding bytes with uninitialized state, all bit patterns valid,
/// `Copy`, `'static`, and `align_of::<Self>() <= ARROW_ALIGNMENT`.
pub unsafe trait ArrowPrimitive: Copy + Default + Send + Sync + 'static {}

unsafe impl ArrowPrimitive for u8 {}
unsafe impl ArrowPrimitive for u16 {}
unsafe impl ArrowPrimitive for u32 {}
unsafe impl ArrowPrimitive for u64 {}
unsafe impl ArrowPrimitive for i8 {}
unsafe impl ArrowPrimitive for i16 {}
unsafe impl ArrowPrimitive for i32 {}
unsafe impl ArrowPrimitive for i64 {}
unsafe impl ArrowPrimitive for f32 {}
unsafe impl ArrowPrimitive for f64 {}

fn layout_for(cap_bytes: usize) -> Layout {
    assert!(cap_bytes > 0 && cap_bytes <= isize::MAX as usize);
    Layout::from_size_align(cap_bytes, ARROW_ALIGNMENT).expect("invalid 64B layout")
}

/// Raw 64-byte aligned owned byte allocation.
struct RawAligned {
    ptr: NonNull<u8>,
    cap_bytes: usize,
}

unsafe impl Send for RawAligned {}
unsafe impl Sync for RawAligned {}

impl Drop for RawAligned {
    fn drop(&mut self) {
        if self.cap_bytes > 0 {
            unsafe {
                dealloc(self.ptr.as_ptr(), layout_for(self.cap_bytes));
            }
        }
    }
}

#[allow(dead_code)]
enum BufferOwner {
    Aligned(RawAligned),
    /// Foreign buffer imported from C `ArrowArray` (keeps the foreign release callback alive).
    Foreign(Arc<dyn Send + Sync>),
}

/// Immutable, reference-counted byte buffer (`O(1)` clone and slice).
///
/// 64-byte aligned when this crate allocated it; foreign and sliced buffers keep the alignment
/// of their source (see the module docs).
#[derive(Clone)]
pub struct Buffer64 {
    ptr: NonNull<u8>,
    len: usize,
    _owner: Option<Arc<BufferOwner>>,
}

unsafe impl Send for Buffer64 {}
unsafe impl Sync for Buffer64 {}

impl std::fmt::Debug for Buffer64 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer64")
            .field("len", &self.len)
            .field("aligned_64", &self.is_aligned_64())
            .finish()
    }
}

impl Default for Buffer64 {
    fn default() -> Self {
        Self::empty()
    }
}

impl Buffer64 {
    /// Empty 64-byte aligned dangling buffer (0 allocations).
    #[inline]
    pub const fn empty() -> Self {
        // 64 is a valid non-null aligned dangling address.
        let ptr = unsafe { NonNull::new_unchecked(ARROW_ALIGNMENT as *mut u8) };
        Self {
            ptr,
            len: 0,
            _owner: None,
        }
    }

    /// Copy a byte slice into a fresh 64-byte aligned `Buffer64`.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        if bytes.is_empty() {
            return Self::empty();
        }
        let mut v = Vec64::<u8>::with_capacity(bytes.len());
        v.extend_from_slice(bytes);
        v.into_buffer()
    }

    /// Copy a typed primitive slice into a fresh 64-byte aligned `Buffer64`.
    pub fn from_slice<T: ArrowPrimitive>(items: &[T]) -> Self {
        let byte_len = std::mem::size_of_val(items);
        if byte_len == 0 {
            return Self::empty();
        }
        let bytes = unsafe { slice::from_raw_parts(items.as_ptr() as *const u8, byte_len) };
        Self::from_bytes(bytes)
    }

    /// Wrap a foreign pointer + length tied to a reference-counted owner (zero-copy C import).
    ///
    /// # Safety
    /// `ptr` must be valid for `len` bytes for as long as `owner` remains alive (or `len == 0`).
    pub unsafe fn from_foreign(ptr: *const u8, len: usize, owner: Arc<dyn Send + Sync>) -> Self {
        if len == 0 || ptr.is_null() {
            return Self::empty();
        }
        Self {
            ptr: unsafe { NonNull::new_unchecked(ptr as *mut u8) },
            len,
            _owner: Some(Arc::new(BufferOwner::Foreign(owner))),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// True when the data pointer sits on a 64-byte boundary (always for empty buffers and for
    /// buffers this crate allocated; not guaranteed for foreign or sliced buffers).
    #[inline]
    pub fn is_aligned_64(&self) -> bool {
        self.len == 0 || (self.ptr.as_ptr() as usize) % ARROW_ALIGNMENT == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    /// Zero-copy slice `[offset .. offset + len]` sharing the same backing allocation.
    /// The result is 64-byte aligned only if `offset` keeps it there.
    pub fn slice_bytes(&self, offset: usize, len: usize) -> Self {
        assert!(offset.checked_add(len).is_some_and(|end| end <= self.len));
        if len == 0 {
            return Self::empty();
        }
        Self {
            ptr: unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(offset)) },
            len,
            _owner: self._owner.clone(),
        }
    }

    /// View this buffer as a typed primitive slice. Panics if misaligned or non-multiple size.
    #[inline]
    pub fn as_typed<T: ArrowPrimitive>(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        let elem = std::mem::size_of::<T>();
        assert_eq!(self.len % elem, 0, "buffer byte len not divisible by element size");
        assert_eq!(
            (self.ptr.as_ptr() as usize) % std::mem::align_of::<T>(),
            0,
            "buffer pointer misaligned for T"
        );
        unsafe { slice::from_raw_parts(self.ptr.as_ptr() as *const T, self.len / elem) }
    }
}

impl Deref for Buffer64 {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

/// Growable 64-byte aligned typed vector that freezes into a [`Buffer64`] in `O(1)` with zero copy.
pub struct Vec64<T: ArrowPrimitive> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
}

unsafe impl<T: ArrowPrimitive> Send for Vec64<T> {}
unsafe impl<T: ArrowPrimitive> Sync for Vec64<T> {}

impl<T: ArrowPrimitive> Default for Vec64<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: ArrowPrimitive> std::fmt::Debug for Vec64<T>
where
    T: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.as_slice().iter()).finish()
    }
}

impl<T: ArrowPrimitive> Vec64<T> {
    #[inline]
    pub const fn new() -> Self {
        assert!(std::mem::size_of::<T>() > 0);
        let ptr = unsafe { NonNull::new_unchecked(ARROW_ALIGNMENT as *mut T) };
        Self { ptr, len: 0, cap: 0 }
    }

    pub fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::new();
        }
        let elem = std::mem::size_of::<T>();
        let cap_bytes = cap.checked_mul(elem).expect("Vec64 capacity overflow");
        let layout = layout_for(cap_bytes);
        let raw = unsafe { alloc(layout) };
        let Some(nn) = NonNull::new(raw as *mut T) else {
            handle_alloc_error(layout);
        };
        Self {
            ptr: nn,
            len: 0,
            cap,
        }
    }

    /// Allocate `len` zero-initialized elements on a 64-byte boundary.
    pub fn zeroed(len: usize) -> Self {
        if len == 0 {
            return Self::new();
        }
        let elem = std::mem::size_of::<T>();
        let cap_bytes = len.checked_mul(elem).expect("Vec64 size overflow");
        let layout = layout_for(cap_bytes);
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(nn) = NonNull::new(raw as *mut T) else {
            handle_alloc_error(layout);
        };
        Self {
            ptr: nn,
            len,
            cap: len,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn push(&mut self, value: T) {
        if self.len == self.cap {
            self.grow(1);
        }
        unsafe {
            self.ptr.as_ptr().add(self.len).write(value);
        }
        self.len += 1;
    }

    #[inline]
    pub fn extend_from_slice(&mut self, other: &[T]) {
        if other.is_empty() {
            return;
        }
        if self.len + other.len() > self.cap {
            self.grow(other.len());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                other.as_ptr(),
                self.ptr.as_ptr().add(self.len),
                other.len(),
            );
        }
        self.len += other.len();
    }

    #[cold]
    fn grow(&mut self, additional: usize) {
        let needed = self.len.checked_add(additional).expect("Vec64 len overflow");
        let new_cap = self.cap.saturating_mul(2).max(needed).max(64 / std::mem::size_of::<T>().max(1)).max(8);
        let elem = std::mem::size_of::<T>();
        let new_bytes = new_cap.checked_mul(elem).expect("Vec64 byte overflow");
        let new_ptr = if self.cap == 0 {
            let layout = layout_for(new_bytes);
            unsafe { alloc(layout) }
        } else {
            let old_bytes = self.cap * elem;
            unsafe { realloc(self.ptr.as_ptr() as *mut u8, layout_for(old_bytes), new_bytes) }
        };
        let Some(nn) = NonNull::new(new_ptr as *mut T) else {
            handle_alloc_error(layout_for(new_bytes));
        };
        self.ptr = nn;
        self.cap = new_cap;
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        let byte_len = self.len * std::mem::size_of::<T>();
        if byte_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr.as_ptr() as *const u8, byte_len) }
        }
    }

    /// Freeze into an immutable [`Buffer64`] in `O(1)` without copying bytes.
    pub fn into_buffer(self) -> Buffer64 {
        let elem = std::mem::size_of::<T>();
        let byte_len = self.len * elem;
        let cap_bytes = self.cap * elem;
        let ptr = unsafe { NonNull::new_unchecked(self.ptr.as_ptr() as *mut u8) };
        std::mem::forget(self);
        if cap_bytes == 0 {
            return Buffer64::empty();
        }
        if byte_len == 0 {
            unsafe {
                dealloc(ptr.as_ptr(), layout_for(cap_bytes));
            }
            return Buffer64::empty();
        }
        Buffer64 {
            ptr,
            len: byte_len,
            _owner: Some(Arc::new(BufferOwner::Aligned(RawAligned { ptr, cap_bytes }))),
        }
    }
}

impl<T: ArrowPrimitive> Drop for Vec64<T> {
    fn drop(&mut self) {
        if self.cap > 0 {
            let cap_bytes = self.cap * std::mem::size_of::<T>();
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, layout_for(cap_bytes));
            }
        }
    }
}

impl<T: ArrowPrimitive> Deref for Vec64<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: ArrowPrimitive> DerefMut for Vec64<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

/// Compact Arrow LSB-first validity / boolean bitmap builder.
pub struct BitmapBuilder {
    bytes: Vec64<u8>,
    bit_len: usize,
    null_count: usize,
}

impl Default for BitmapBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl BitmapBuilder {
    pub const fn new() -> Self {
        Self {
            bytes: Vec64::new(),
            bit_len: 0,
            null_count: 0,
        }
    }

    pub fn with_capacity(bits: usize) -> Self {
        Self {
            bytes: Vec64::with_capacity(bits.div_ceil(8)),
            bit_len: 0,
            null_count: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, valid: bool) {
        let byte_idx = self.bit_len >> 3;
        let bit_idx = self.bit_len & 7;
        if bit_idx == 0 {
            self.bytes.push(0);
        }
        if valid {
            self.bytes.as_mut_slice()[byte_idx] |= 1u8 << bit_idx;
        } else {
            self.null_count += 1;
        }
        self.bit_len += 1;
    }

    pub fn len(&self) -> usize {
        self.bit_len
    }

    pub fn is_empty(&self) -> bool {
        self.bit_len == 0
    }

    pub fn null_count(&self) -> usize {
        self.null_count
    }

    pub fn finish(self) -> (Buffer64, usize) {
        let nc = self.null_count;
        (self.bytes.into_buffer(), nc)
    }
}

/// Test whether bit `i` is set in an Arrow LSB-first bitmap slice.
#[inline]
pub fn bitmap_get(bytes: &[u8], i: usize) -> bool {
    (bytes[i >> 3] >> (i & 7)) & 1 != 0
}

//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX upscaler, say): the host
//! device, a title texture's host copy in the state the library is told,
//! and the host list itself.

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};

use crate::object::This;

/// The host D3D12 device, created on first use; `None` without a host GPU.
pub fn host_device() -> Option<ID3D12Device> {
    crate::host::host().map(|h| h.device.clone())
}

/// The active host list for one synchronous external recording call.
pub struct Recording<'a>(&'a crate::host::HostList);

impl Recording<'_> {
    /// Move a title texture to the state the provider will see. The list
    /// holds the backing resource through submission.
    pub fn texture(&self, resource: This, state: u32) -> Option<(ID3D12Resource, u32)> {
        let texture = crate::resource::host_resource(resource)?.clone();
        crate::list::ensure_state(self.0, resource, state);
        let state = crate::host::legal_state(&texture, state);
        Some((texture, state))
    }

    /// Prepare aliases, mip uploads and depth twins like a compute SRV.
    pub fn prepare_input(&self, resource: This) -> Option<()> {
        let texture = crate::resource::host_resource(resource)?;
        let aliased = crate::resource::alias_of(resource)
            .is_some_and(|source| crate::texture::alias(self.0, resource, source));
        if !aliased && crate::texture::title_written(texture) {
            crate::texture::upload_from(self.0, resource, 0);
        }
        self.0.twin_use(resource, false, false);
        Some(())
    }

    /// Access flushes any pending host barriers before the provider runs.
    pub fn commands(&self) -> &ID3D12GraphicsCommandList {
        &self.0.list
    }

    /// The host address of `[address, address + len)` of a title buffer,
    /// its host copy brought up to date before this list runs (as a root
    /// view's); `None` outside one title buffer.
    pub fn title_buffer(&self, address: u64, len: u64) -> Option<u64> {
        let shadow = crate::shadow::find(address, 1)?;
        if shadow.left(address) < len {
            return None;
        }
        shadow.refresh(self.0, address, len);
        Some(shadow.gpu(address))
    }

    /// The host address of `[address, address + len)` of a title buffer as
    /// the card holds it, not brought up from the CPU's copy (for what the
    /// card itself wrote there); `None` outside one title buffer.
    pub fn title_buffer_on_card(&self, address: u64, len: u64) -> Option<u64> {
        let shadow = crate::shadow::find(address, 1)?;
        if shadow.left(address) < len {
            return None;
        }
        Some(shadow.gpu(address))
    }

    /// Keeps `object` alive until this list has run and is reset.
    pub fn keep(&self, object: &impl windows::core::Interface) {
        self.0.keep(object);
    }
}

/// The producer recorded its output on the host's command list.
pub fn output_written(resource: This) {
    crate::texture::host_written(resource);
}

/// Settle submitted title work before releasing a provider's private GPU resources.
pub fn finish_submitted() {
    crate::queue::before_sync();
    crate::host::settle_for_fence();
}

/// Runs `f` with the host list behind the title list `list` (open for
/// recording); `None` without one. What `f` binds (descriptor heaps, root
/// signatures, pipeline) is replaced before the list's next draw or
/// dispatch.
pub fn record<R>(list: This, f: impl FnOnce(&Recording<'_>) -> R) -> Option<R> {
    let list = crate::list::thin::for_external(list)?;
    let mut out = None;
    crate::list::with_state(list, |host, state| {
        out = Some(f(&Recording(host)));
        state.external_compute();
    });
    out
}

/// A title texture's host copy, moved to the host resource `state` in
/// `list`, and the state it is in (`crate::streamline`, ported from the
/// VIctory-NVIDIA fork). `None` for a buffer.
pub(crate) fn host_texture(list: &crate::host::HostList, resource: This, state: u32) -> Option<(ID3D12Resource, u32)> {
    let texture = crate::resource::host_resource(resource)?.clone();
    crate::list::ensure_state(list, resource, state);
    let state = crate::host::legal_state(&texture, state);
    Some((texture, state))
}

/// Prepares a title-authored input as a compute shader's resource view would
/// be (`crate::streamline`).
pub(crate) fn prepare_input(list: &crate::host::HostList, resource: This) -> Option<()> {
    let texture = crate::resource::host_resource(resource)?;
    let aliased = crate::resource::alias_of(resource).is_some_and(|source| crate::texture::alias(list, resource, source));
    if !aliased && crate::texture::title_written(texture) {
        crate::texture::upload_from(list, resource, 0);
    }
    list.twin_use(resource, false, false);
    Some(())
}

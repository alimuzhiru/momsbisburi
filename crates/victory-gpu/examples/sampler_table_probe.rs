//! Which parts of a static sampler make it a new entry in the card's table of
//! static samplers (2,032 distinct ones; the 2,032nd removes the device)?
//! Makes 2,100 root signatures, each with one static sampler alike in state,
//! kept alive, that differ only in `MODE`: `register` (ShaderRegister),
//! `space` (RegisterSpace), `state` (MipLODBias: the control, expected to
//! fail near 2,032). Prints where the device is removed, if it is.
//!
//!     MODE=register cargo run --release -p victory-gpu --example sampler_table_probe
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;

fn main() -> windows::core::Result<()> {
    let mode = std::env::var("MODE").unwrap_or_else(|_| "register".into());
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let mut device: Option<ID3D12Device> = None;
        for i in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(i) else { break };
            if String::from_utf16_lossy(&adapter.GetDesc1()?.Description).contains("NVIDIA") {
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
                break;
            }
        }
        let device = device.expect("an NVIDIA adapter");
        let mut kept = Vec::new();
        for i in 0..2100u32 {
            let mut s = D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                MaxAnisotropy: 1,
                MaxLOD: 12.0,
                ..Default::default()
            };
            match mode.as_str() {
                "register" => s.ShaderRegister = i,
                "space" => s.RegisterSpace = i,
                "visibility" => s.ShaderVisibility = D3D12_SHADER_VISIBILITY([0, 1, 5][i as usize % 3]),
                _ => s.MipLODBias = i as f32 / 256.0,
            }
            let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumStaticSamplers: 1, pStaticSamplers: &s, ..Default::default() },
                },
            };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
            let blob = blob.unwrap();
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            match device.CreateRootSignature::<ID3D12RootSignature>(0, bytes) {
                Ok(r) => kept.push(r),
                Err(e) => {
                    println!("{mode}: root signature {i} refused: {e:?}");
                    break;
                }
            }
            if let Err(e) = device.GetDeviceRemovedReason() {
                println!("{mode}: device removed after root signature {i}: {e:?}");
                return Ok(());
            }
        }
        println!("{mode}: {} root signatures kept, device {:?}", kept.len(), device.GetDeviceRemovedReason());
    }
    Ok(())
}

use super::*;

fn put(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// A description with `present` pairs non-null.
fn description(present: &[usize]) -> Description {
    let mut d = vec![0u8; DESCRIPTION];
    d[..8].copy_from_slice(&0x1234u64.to_le_bytes());
    for &i in present {
        d[8 + 16 * i..16 + 16 * i].copy_from_slice(&(0x1000 * (i as u64 + 1)).to_le_bytes());
        d[16 + 16 * i..24 + 16 * i].copy_from_slice(&0x200u64.to_le_bytes());
    }
    Description::parse(&d).unwrap()
}

#[test]
fn stages_come_in_stream_order() {
    let d = description(&[0, 1, 2, 3, 4, 5]);
    assert_eq!(d.root, 0x1234);
    assert_eq!(d.pairs[2], (0x3000, 0x200));
    assert_eq!(graphics_stages(&d).unwrap(), [(VERTEX, HwStage::Vs), (PIXEL, HwStage::Ps)]);
    // Mesh and pixel; a mesh program alone (depth only).
    assert_eq!(graphics_stages(&description(&[0, 1, 2, 3, 6, 7])).unwrap(), [(MESH, HwStage::Ms), (PIXEL, HwStage::Ps)]);
    assert_eq!(graphics_stages(&description(&[0, 1, 6, 7])).unwrap(), [(MESH, HwStage::Ms)]);
    assert!(graphics_stages(&description(&[0, 1, 2, 3])).is_err(), "no vertex stage");
    assert!(graphics_stages(&description(&[0, 1, 4, 5, 6, 7])).is_err(), "vertex and mesh");
    assert!(graphics_stages(&description(&[0, 1, 4, 5, 8, 9])).is_err(), "an unknown stage");
    assert!(graphics_stages(&description(&[1, 4, 5])).is_err(), "no state");
    assert!(Description::parse(&[0; 64]).is_none());
}

/// Pair 1 with the given targets, depth format, and elements (name, numbers), packed as the
/// title's are (unaligned).
fn meta_part(targets: [u8; 8], depth: u8, elements: &[(&str, [u32; 6])]) -> Vec<u8> {
    let mut b = vec![0u8; META_LAYOUT + 4];
    b[0x10..0x18].copy_from_slice(&targets);
    put(&mut b, 0x1c, u32::MAX);
    b[0x24] = depth;
    b[0x25] = 1;
    b[0x26] = 3;
    put(&mut b, 0x28, 1);
    put(&mut b, META_LAYOUT, elements.len() as u32);
    for (name, numbers) in elements {
        b.extend_from_slice(&(name.len() as u32 + 1).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.push(0);
        for n in numbers {
            b.extend_from_slice(&n.to_le_bytes());
        }
    }
    let layout = (b.len() - META_LAYOUT) as u32;
    put(&mut b, 0x38, layout);
    b.resize(b.len().next_multiple_of(4), 0);
    b
}

#[test]
fn the_d3d12_part_reads() {
    let b = meta_part([87, 0, 0, 0, 0, 0, 0, 0], 20, &[("POSITION", [0, 6, 0, 0, 0, 0]), ("COLOR", [0, 28, 0, 12, 0, 0]), ("TEXCOORD", [1, 16, 2, 16, 1, 1])]);
    let m = meta(&b).unwrap();
    assert_eq!((m.target_count(), m.depth_format, m.topology, m.sample_mask, m.samples), (1, 20, 3, u32::MAX, [1, 0]));
    let names: Vec<&str> = m.inputs.iter().map(|e| e.name.to_str().unwrap()).collect();
    assert_eq!(names, ["POSITION", "COLOR", "TEXCOORD"]);
    assert_eq!(m.inputs[2].numbers, [1, 16, 2, 16, 1, 1]);
    // Targets count up to the last with a format.
    let m = meta(&meta_part([28, 0, 0, 34, 0, 0, 0, 0], 0, &[])).unwrap();
    assert_eq!((m.target_count(), m.inputs.len()), (4, 0));
    // A layout longer than its part, a name without its NUL, a short part.
    let mut long = b.clone();
    put(&mut long, 0x38, 0x400);
    assert!(meta(&long).is_err());
    let mut unterminated = b.clone();
    unterminated[0x50 + 4 + 8] = b'X';
    assert!(meta(&unterminated).is_err());
    assert!(meta(&b[..0x40]).is_err());
}

/// Pair 0 with the registers as most of the title's descriptions have them: no culling,
/// depth off, one target written and not blended.
fn state_part() -> Vec<u8> {
    let mut s = vec![0u8; 0x184];
    put(&mut s, reg::LAYOUT, 4);
    put(&mut s, reg::CLIP_CNTL, 0x0008_0000);
    put(&mut s, reg::SC_MODE_CNTL, 0x0020_1a40);
    put(&mut s, reg::DEPTH_CONTROL, 0x0070_07f0);
    put(&mut s, reg::STENCILREFMASK, 0x0100_ff00);
    put(&mut s, reg::TARGET_MASK, u32::MAX);
    for i in 0..8 {
        put(&mut s, reg::BLEND0_CONTROL + 4 * i, 0x8000_0000);
    }
    put(&mut s, reg::CONSERVATIVE_CNTL, 0x0010_0000);
    s
}

#[test]
fn registers_read_as_d3d12_state() {
    let s = state(&state_part(), 1).unwrap();
    let t = s.blend.RenderTarget[0];
    assert!(!t.BlendEnable.as_bool());
    assert_eq!((t.SrcBlend, t.DestBlend, t.RenderTargetWriteMask), (D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 15));
    assert!(!s.blend.IndependentBlendEnable.as_bool());
    assert_eq!((s.rasterizer.CullMode, s.rasterizer.FillMode), (D3D12_CULL_MODE_NONE, D3D12_FILL_MODE_SOLID));
    assert!(s.rasterizer.FrontCounterClockwise.as_bool() && s.rasterizer.DepthClipEnable.as_bool());
    assert_eq!(s.rasterizer.ConservativeRaster, D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF);
    assert!(!s.depth.DepthEnable.as_bool() && !s.depth.StencilEnable.as_bool());
    assert_eq!((s.depth.DepthFunc, s.depth.DepthWriteMask), (D3D12_COMPARISON_FUNC_ALWAYS, D3D12_DEPTH_WRITE_MASK_ZERO));
    assert_eq!((s.depth.StencilReadMask, s.depth.StencilWriteMask), (0xff, 0));

    let mut p = state_part();
    // Alpha blending with the alpha's own factors (ONE, INV_SRC_ALPHA); RT1 additive with
    // SRC_COLOR, its alpha taking the colour factors (as alpha ones), and written red only.
    put(&mut p, reg::BLEND0_CONTROL, 0xe501_0504);
    put(&mut p, reg::BLEND0_CONTROL + 4, 0xc000_0102);
    put(&mut p, reg::TARGET_MASK, 0x1f);
    // Cull back, clockwise front, wireframe, polygon offset 1 and slope 1 (16 / 16), no z clip.
    put(&mut p, reg::SC_MODE_CNTL, 0x0020_1a2e);
    put(&mut p, reg::POLY_OFFSET_FRONT_SCALE, 16f32.to_bits());
    put(&mut p, reg::POLY_OFFSET_FRONT_OFFSET, 1f32.to_bits());
    put(&mut p, reg::CLIP_CNTL, 0x0c08_0000);
    put(&mut p, reg::CONSERVATIVE_CNTL, 0x00e0_0441);
    // Depth on, written, LESS_EQUAL; stencil on, EQUAL front, back NOT_EQUAL with its own
    // operations; masks 0x40 and 0x0f.
    put(&mut p, reg::DEPTH_CONTROL, 0x0050_02b7);
    put(&mut p, reg::STENCIL_CONTROL, 0x0098_0030);
    put(&mut p, reg::STENCILREFMASK, 0x010f_4000);
    let s = state(&p, 2).unwrap();
    let [a, b] = [s.blend.RenderTarget[0], s.blend.RenderTarget[1]];
    assert!(a.BlendEnable.as_bool());
    assert_eq!((a.SrcBlend, a.BlendOp, a.DestBlend), (D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_OP_ADD, D3D12_BLEND_INV_SRC_ALPHA));
    assert_eq!((a.SrcBlendAlpha, a.DestBlendAlpha), (D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA));
    assert_eq!((b.SrcBlend, b.DestBlend, b.SrcBlendAlpha, b.DestBlendAlpha), (D3D12_BLEND_SRC_COLOR, D3D12_BLEND_ONE, D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_ONE));
    assert_eq!((a.RenderTargetWriteMask, b.RenderTargetWriteMask), (15, 1));
    assert!(s.blend.IndependentBlendEnable.as_bool());
    let r = s.rasterizer;
    assert_eq!((r.CullMode, r.FillMode, r.DepthBias, r.SlopeScaledDepthBias), (D3D12_CULL_MODE_BACK, D3D12_FILL_MODE_WIREFRAME, 1, 1.0));
    assert!(!r.FrontCounterClockwise.as_bool() && !r.DepthClipEnable.as_bool());
    assert_eq!(r.ConservativeRaster, D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON);
    let d = s.depth;
    assert!(d.DepthEnable.as_bool() && d.StencilEnable.as_bool());
    assert_eq!((d.DepthFunc, d.DepthWriteMask), (D3D12_COMPARISON_FUNC_LESS_EQUAL, D3D12_DEPTH_WRITE_MASK_ALL));
    assert_eq!((d.StencilReadMask, d.StencilWriteMask), (0x40, 0x0f));
    assert_eq!(d.FrontFace.StencilFunc, D3D12_COMPARISON_FUNC_EQUAL);
    assert_eq!((d.FrontFace.StencilFailOp, d.FrontFace.StencilPassOp, d.FrontFace.StencilDepthFailOp), (D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_REPLACE, D3D12_STENCIL_OP_KEEP));
    assert_eq!(d.BackFace.StencilFunc, D3D12_COMPARISON_FUNC_NOT_EQUAL);
    assert_eq!((d.BackFace.StencilPassOp, d.BackFace.StencilDepthFailOp), (D3D12_STENCIL_OP_INCR, D3D12_STENCIL_OP_DECR));

    // Refused: both faces culled, an unknown blend factor, a stencil operation D3D12 has
    // not, a short part.
    let mut both = state_part();
    put(&mut both, reg::SC_MODE_CNTL, 0x0020_1a43);
    assert!(state(&both, 1).is_err());
    let mut factor = state_part();
    put(&mut factor, reg::BLEND0_CONTROL, 0xc000_000b);
    assert!(state(&factor, 1).is_err());
    let mut op = state_part();
    put(&mut op, reg::STENCIL_CONTROL, 0x2);
    assert!(state(&op, 1).is_err());
    assert!(state(&state_part()[..0x100], 1).is_err());
    let mut unknown = state_part();
    put(&mut unknown, reg::LAYOUT, 5);
    assert!(state(&unknown, 1).is_err());
}

/// A mesh pipeline's registers sit 0x54 bytes later.
#[test]
fn mesh_pipelines_have_their_registers_later() {
    let vertex = state_part();
    let mut mesh = vec![0u8; 0x54];
    mesh.extend_from_slice(&vertex);
    put(&mut mesh, reg::LAYOUT, 6);
    put(&mut mesh, 0x54 + reg::LAYOUT, 0);
    put(&mut mesh, 0x54 + reg::SC_MODE_CNTL, 0x0020_1a42);
    put(&mut mesh, 0x54 + reg::POLY_OFFSET_FRONT_SCALE, 16f32.to_bits());
    let s = state(&mesh, 1).unwrap();
    assert_eq!((s.rasterizer.CullMode, s.rasterizer.SlopeScaledDepthBias), (D3D12_CULL_MODE_BACK, 1.0));
    // Read with the vertex layout the same bytes would be other registers.
    put(&mut mesh, reg::LAYOUT, 4);
    assert!(state(&mesh, 1).map_or(true, |s| s.rasterizer.CullMode != D3D12_CULL_MODE_BACK));
}

#[test]
fn the_state_goes_in_as_a_streams_would() {
    let meta = meta_part([28, 0, 0, 0, 0, 0, 0, 0], 40, &[("POSITION", [0, 6, 0, 0, 0, 0]), ("TEXCOORD", [0, 16, 1, 0, 0, 0])]);
    let g = graphics_state(&state_part(), &meta).unwrap();
    assert_eq!((g.targets.NumRenderTargets, g.topology.0, g.samples.Count, g.sample_mask), (1, 3, 1, u32::MAX));
    assert_eq!(g.depth_format, DXGI_FORMAT_D32_FLOAT);
    assert_eq!(g.names.iter().map(|n| n.to_str().unwrap()).collect::<Vec<_>>(), ["POSITION", "TEXCOORD"]);
    assert_eq!((g.inputs[1].InputSlot, g.inputs[1].Format), (1, DXGI_FORMAT_R32G32_FLOAT));
    assert_eq!(g.rasterizer.CullMode, D3D12_CULL_MODE_NONE);
    assert!(!g.depth.DepthEnable.as_bool());
}

/// What of a graphics state reaches the host's output: render targets past the count, those
/// past the first without independent blending, and the factors of targets that do not
/// blend left out.
fn canonical(g: &GraphicsState) -> String {
    let b = &g.blend;
    let n = g.targets.NumRenderTargets as usize;
    let shown = if b.IndependentBlendEnable.as_bool() { n } else { n.min(1) };
    let targets: Vec<String> = b.RenderTarget[..shown]
        .iter()
        .map(|t| {
            let factors = if t.BlendEnable.as_bool() {
                format!("{:?}", (t.SrcBlend, t.DestBlend, t.BlendOp, t.SrcBlendAlpha, t.DestBlendAlpha, t.BlendOpAlpha))
            } else {
                "off".into()
            };
            format!("{factors} mask {}", t.RenderTargetWriteMask)
        })
        .collect();
    let d = &g.depth;
    let stencil = if d.StencilEnable.as_bool() { format!("{:?}", (d.StencilReadMask, d.StencilWriteMask, d.FrontFace, d.BackFace)) } else { "off".into() };
    let depth = if d.DepthEnable.as_bool() { format!("{:?}", (d.DepthWriteMask, d.DepthFunc)) } else { "off".into() };
    let inputs: Vec<String> = g.inputs.iter().zip(&g.names).map(|(e, n)| format!("{n:?} {} {} {} {} {} {}", e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate)).collect();
    format!(
        "{} {targets:?} {} {:?} {depth} {stencil} {inputs:?} {} {:?} {} {:?}",
        b.AlphaToCoverageEnable.0, g.sample_mask, g.rasterizer, g.topology.0, &g.targets.RTFormats[..n], g.depth_format.0, g.samples
    )
}

/// `VICTORY_DESERIALIZE_TEST_DIR` and `VICTORY_DESERIALIZE_TEST_BOOK=<pipelines dir>` of the
/// same run: each vertex-plus-pixel description whose programs the book's containers hold
/// is made as the module makes it, and its state compared with those of the pipelines the
/// title created from the same two containers.
#[test]
#[ignore = "needs saved descriptions and the run's pipeline book"]
fn saved_descriptions_match_the_titles_pipelines() {
    let (Some(dir), Some(book)) = (std::env::var_os("VICTORY_DESERIALIZE_TEST_DIR"), std::env::var_os("VICTORY_DESERIALIZE_TEST_BOOK")) else {
        return;
    };
    let (shaders, pipelines) = super::super::known::book_in(std::path::Path::new(&book));
    let mut by_head: HashMap<(HwStage, Head), [u8; 32]> = HashMap::new();
    for (_, hash, bytes) in &shaders {
        for key in heads(bytes) {
            by_head.entry(key).or_insert(*hash);
        }
    }
    let mut states: HashMap<Vec<[u8; 32]>, Vec<String>> = HashMap::new();
    for (hashes, g) in &pipelines {
        if let Some(g) = g {
            states.entry(hashes.clone()).or_default().push(canonical(g));
        }
    }
    // (pixel container, state) of each mesh pipeline created.
    let stage_of: HashMap<[u8; 32], u8> = shaders.iter().map(|(s, h, _)| (*h, *s)).collect();
    let mut mesh_states: Vec<([u8; 32], String)> = Vec::new();
    for (hashes, g) in &pipelines {
        if let (Some(g), [m, p]) = (g, &hashes[..])
            && stage_of.get(m) == Some(&7)
        {
            mesh_states.push((*p, canonical(g)));
        }
    }
    let mut outcomes: HashMap<&str, usize> = HashMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if !path.file_name().unwrap().to_string_lossy().starts_with("1c8-") {
            continue;
        }
        let b = std::fs::read(&path).unwrap();
        let pairs = u32_at(&b, 12) as usize;
        let d = Description::parse(&b[24..24 + DESCRIPTION]).unwrap();
        let mut parts = HashMap::new();
        let mut at = 24 + DESCRIPTION;
        for _ in 0..pairs {
            let (ptr, size) = (u64_at(&b, at), u64_at(&b, at + 8) as usize);
            parts.insert(ptr, b[at + 16..at + 16 + size].to_vec());
            at += 16 + size;
        }
        let outcome = (|| {
            let stages = graphics_stages(&d).map_err(|_| "not read")?;
            // Mesh descriptions of an old dump lack their mesh code: matched by the pixel
            // container against pipelines of it and a mesh container.
            if std::env::var_os("VICTORY_DESERIALIZE_TEST_MESH").is_some() {
                if stages[0].1 != HwStage::Ms || stages.len() < 2 {
                    return Err("not mesh");
                }
                let code = parts.get(&d.pairs[PIXEL].0).ok_or("a program not saved")?;
                let head: Head = code[..HEAD].try_into().unwrap();
                let ps = *by_head.get(&(HwStage::Ps, head)).ok_or("a program in no container of the book")?;
                let g = graphics_state(&parts[&d.pairs[STATE].0], &parts[&d.pairs[META].0]).map_err(|_| "state not read")?;
                let mine = canonical(&g);
                let created: Vec<&String> = mesh_states.iter().filter(|(p, _)| *p == ps).map(|(_, s)| s).collect();
                if created.is_empty() {
                    return Err("no pipeline of these containers created");
                }
                if created.contains(&&mine) {
                    return Ok("the state of a pipeline the title created");
                }
                if std::env::var_os("VICTORY_DESERIALIZE_TEST_SHOW").is_some() {
                    let common = |s: &String| s.bytes().zip(mine.bytes()).take_while(|(a, b)| a == b).count();
                    let near = created.iter().max_by_key(|s| common(s)).unwrap();
                    let at = common(near).saturating_sub(60);
                    eprintln!("{}\n  ours  {}\n  title {}", path.display(), &mine[at..(at + 220).min(mine.len())], &near[at..(at + 220).min(near.len())]);
                }
                return Ok("a state the title's pipelines of these containers have not");
            }
            let mut hashes = Vec::new();
            for (pair, stage) in stages {
                let code = parts.get(&d.pairs[pair].0).ok_or("a program not saved")?;
                let head: Head = code[..HEAD].try_into().unwrap();
                hashes.push(*by_head.get(&(stage, head)).ok_or("a program in no container of the book")?);
            }
            let created = states.get(&hashes).ok_or("no pipeline of these containers created")?;
            let g = graphics_state(&parts[&d.pairs[STATE].0], &parts[&d.pairs[META].0]).map_err(|_| "state not read")?;
            let mine = canonical(&g);
            if created.contains(&mine) {
                return Ok::<_, &str>("the state of a pipeline the title created");
            }
            if std::env::var_os("VICTORY_DESERIALIZE_TEST_SHOW").is_some() {
                // The created state closest to ours, and where they part.
                let common = |s: &String| s.bytes().zip(mine.bytes()).take_while(|(a, b)| a == b).count();
                let near = created.iter().max_by_key(|s| common(s)).unwrap();
                let at = common(near).saturating_sub(60);
                eprintln!("{}\n  ours  {}\n  title {}", path.display(), &mine[at..(at + 220).min(mine.len())], &near[at..(at + 220).min(near.len())]);
            }
            Ok("a state the title's pipelines of these containers have not")
        })();
        *outcomes.entry(outcome.unwrap_or_else(|e| e)).or_default() += 1;
    }
    eprintln!("{outcomes:#?}");
}

/// `VICTORY_DESERIALIZE_TEST_DIR=<dir>` of `VICTORY_DESERIALIZE_DUMP` files: every graphics
/// description in it is read, and the reasons for those that are not are counted.
#[test]
#[ignore = "needs saved descriptions"]
fn saved_descriptions_read() {
    let Some(dir) = std::env::var_os("VICTORY_DESERIALIZE_TEST_DIR") else { return };
    let mut outcomes: HashMap<String, usize> = HashMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if !path.file_name().unwrap().to_string_lossy().starts_with("1c8-") {
            continue;
        }
        let b = std::fs::read(&path).unwrap();
        let pairs = u32_at(&b, 12) as usize;
        let d = Description::parse(&b[24..24 + DESCRIPTION]).unwrap();
        // The parts saved, by their place in title memory.
        let mut parts = HashMap::new();
        let mut at = 24 + DESCRIPTION;
        for _ in 0..pairs {
            let (ptr, size) = (u64_at(&b, at), u64_at(&b, at + 8) as usize);
            parts.insert(ptr, b[at + 16..at + 16 + size].to_vec());
            at += 16 + size;
        }
        let outcome = graphics_stages(&d).and_then(|_| {
            let part = |i: usize| parts.get(&d.pairs[i].0).ok_or("a part not saved");
            graphics_state(part(STATE)?, part(META)?).map(|_| ())
        });
        *outcomes.entry(format!("{outcome:?}")).or_default() += 1;
    }
    eprintln!("{outcomes:#?}");
    let total: usize = outcomes.values().sum();
    assert!(outcomes.get("Ok(())").copied().unwrap_or(0) * 10 >= total * 9, "{outcomes:?}");
}

# Surface Texture Studio

![Surface Texture Studio v1.1 Hero](banners/banner_1_hero_ai_studio.png)

**True 3D Volumetric Surface Displacer, Multi-AI Heightmap & Stamp Studio, and Installed Texture Pack Browser for OrcaSlicer 2.5+.**

Apply real, watertight 3D surface textures and bold raised medallion stamps to any `.STL` or `.3MF` model—or start right away with 6 built-in watertight starter shapes—directly inside OrcaSlicer.

![Multi-AI Heightmap & 3D Stamp Studio](banners/banner_2_multi_ai_heightmaps.png)

## Highlights (v1.1.0)

- **36 Built-In Volumetric 3D Procedural Textures** across 6 categories (*Natural*, *Grip & Tactical*, *Architectural*, *Geometric & Tech*, *Fabric & Organic*, *Waves & Art*)—computed in true 3D space with zero UV seams.
- **Multi-AI Heightmap & 3D Stamp Studio (6 Providers + Photo-to-Depth Img2Img)**:
  - **Cloudflare Workers AI** *(Free Tier: FLUX.1 Schnell text-to-image + FLUX.2 Klein 4B image-to-image)*
  - **Local Ollama** (`x/flux2-klein:4b`, 100% private & offline)
  - **Google Gemini** (`imagen-3.0-generate-002`)
  - **OpenAI** (`gpt-image-1`)
  - **Pollinations.ai** & **Hugging Face**
  - Switch between **Seamless Texture** and **Bold 3D Stamp** modes, toggle **Original / AI Map**, download the PNG, or save directly to your personal library.
- **Installed OrcaSlicer Texture Packs Auto-Discovery (`Packs`)**: Automatically scans your installed local and Orca Cloud texture packs (both extracted and `.whl` packs) plus an optional custom folder so you can wrap any 2K pack texture onto 3D geometry in one click.
- **Personal Texture Library (`#37+`)**: Save custom heightmaps and AI creations to `~/.surface_texture_studio_library/` so they persist across plugin updates and restore both the map and your projection/smoothing preset in one click.

![Installed Packs & Personal Library #37+](banners/banner_3_packs_and_library.png)

- **Auto-Fit Chamfer-Safe Stamps & Seamless Engine**:
  - **Auto-Fit Stamp** automatically centers `Top Stamp` and `Front Stamp` with a 12% chamfer-safe margin (or uncheck for manual scaling up to `200 mm`).
  - **Auto-Seamless Blend** softens tile boundaries for wrap-around textures.
  - **FDM Smooth (`0.0–3.0 px`)** and percentile height normalization prevent spiky, unprintable micro-noise.
- **Conformal Watertight Subdivision (`0 open edges`)**: Automatically subdivides coarse meshes up to Ultra (200k triangles) while keeping the `Z = 0` build-plate contact surface completely flat.
- **Printer-Preserving `.3MF` & Binary `.STL` Export**: Never overwrites your OrcaSlicer printer, filament, or process profiles.
- **Native `Plugins → Configuration` & One-Dialog Permissions**: Manage AI keys, Auto-Save folders, Export folders, Extra Pack folders, Theme (Auto/Dark/Light), and Language (`EN`, `PT`, `ES`, `DE`, `FR`, `ZH`, `JA`) natively inside OrcaSlicer.

![100% Watertight & Printer-Preserving .3MF](banners/banner_4_watertight_workflow.png)

## Installation

1. **Orca Cloud (Recommended):** Open **Plugins → Cloud** inside OrcaSlicer 2.5+, search for **Surface Texture Studio**, and click **Install**.
2. **Manual Install:** Download `surface_texture_studio_any.py` from the latest GitHub Release and install it via **Plugins → Install from file** in OrcaSlicer 2.5+.
3. Accept the single upfront permissions dialog when activating the plugin, then open the **Surface Texture Studio** tab (or launch from **Plugins → Run**).

## Quick Start

1. Upload any `.STL` or `.3MF` model, or choose one of the 6 starter shapes (*Cylinder*, *Planter*, *Box*, *Coaster*, *Tool Grip*, *Orb*).
2. Pick one of the **36 procedural textures**, click **`Packs`** to use a texture from your installed OrcaSlicer texture packs, click **`My Library`** for your saved `#37+` textures, or open **`Image / AI`** to upload a logo or generate a heightmap/stamp with AI.
3. Tune **Relief Depth**, **Pattern Scale**, **Projection** (*3D Wrap*, *Cylinder Wrap*, *Top Stamp*, *Front Stamp*), **FDM Smooth**, and **Mesh Detail**.
4. Inspect the live WebGL 3D preview (toggle **Before / After** anytime) and click **Export .3MF** or **Export .STL**.

## Support

If **Surface Texture Studio** helps your 3D printing projects, you can support ongoing development on [Ko-fi](https://ko-fi.com/sevenlabs3d).

## License

MIT License — see [LICENSE](LICENSE).

# Changelog

## [1.1.0] - 2026-12-31

### Added
- **Multi-AI Heightmap & Stamp Studio**: Generate seamless 3D surface textures or bold raised 3D medallion stamps from text prompts—or convert uploaded photos into 3D depth maps—using 6 AI providers including free-tier Cloudflare Workers AI, Local Ollama, Google Gemini, OpenAI, Pollinations.ai, and Hugging Face.
- **Installed Texture Packs Browser**: Automatically discovers textures from your installed local and Orca Cloud texture packs (plus an optional custom folder) and applies them directly to 3D models in one click.
- **Personal Texture Library (#37+)**: Save custom heightmaps and AI-generated stamps to a persistent personal library that survives plugin updates and restores each texture's projection and smoothing settings.
- **Auto-Fit Chamfer-Safe Stamps**: Automatically scales and centers Top and Front stamps with a 12% margin so raised logos and medallions stay cleanly inside beveled edges, with optional manual scaling up to 200 mm.
- **Auto-Seamless Blending & FDM Smooth**: Built-in seamless edge blending and adjustable relief smoothing (`0.0–3.0 px`) keep displaced surfaces clean and easy to slice.
- **Native Configuration Panel & Upfront Permissions**: Configure AI providers, auto-save folders, custom export folders, extra pack folders, theme, and language in OrcaSlicer's **Plugins → Configuration** panel, with a single combined permission prompt when activating the plugin.

### Improved
- Refined Light and Dark mode contrast across menus, dropdowns, and configuration panels.
- Replaced incompatible icons for crisp display on Windows, macOS, and Linux.
- Expanded all 7 languages (`EN`, `PT`, `ES`, `DE`, `FR`, `ZH`, `JA`) to cover every texture name, category, AI studio control, library action, and configuration setting.

## [1.0.0] - 2026-12-27

### Added
- Initial public release of **Surface Texture Studio** for OrcaSlicer 2.5+.
- Conformal manifold longest-edge subdivision engine guaranteeing `0 open edges` on watertight meshes (Fast / Balanced / High / Ultra 200k).
- 36 volumetric 3D procedural textures across 6 categories (Natural, Grip & Tactical, Architectural, Geometric & Tech, Fabric & Organic, Waves & Art): Wood Grain, Pebble Leather, Chiseled Stone, Cast Concrete, Woven Fabric, Diamond Knurling, Organic Voronoi, Water Ripples, and Fuzzy Skin 3D.
- Custom PNG/JPG/WebP Heightmap & Logo Stamp mode with Nyquist anti-aliased 3D Wrap, Top Stamp, and Front Stamp projections, auto-contrast, and white-background auto-invert.
- Spec-compliant `.3MF` multi-object scene loader applying `<component>` and `<build><item>` transform matrices.
- 6 built-in pole-free watertight starter shapes: Cylinder, Tapered Planter, Rounded Box, Coaster, Tool Grip, and Flat-Bottom Sphere.
- FDM-safe `Z = 0` bed-contact masking with adjustable fade margin.
- Interactive WebGL 3D studio viewport with zero-hole binary mesh streaming and Before/After toggle.
- Printer-preserving `.3MF` and binary `.STL` export with optional custom export folder in Settings.
- Complete 7-language interface (`EN`, `PT`, `ES`, `DE`, `FR`, `ZH`, `JA`).

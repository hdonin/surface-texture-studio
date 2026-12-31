**True 3D Volumetric Mesh Displacer, Multi-AI Heightmap & Stamp Studio, and Installed Texture Pack Browser for OrcaSlicer 2.5+.**

Apply real, watertight 3D surface textures and raised medallion stamps directly to any `.STL` or `.3MF` model—or start immediately with 6 built-in starter shapes—without leaving OrcaSlicer.

### What's New in v1.1.0
- **Multi-AI Heightmap & Stamp Studio (6 Providers + Img2Img)**: Generate seamless 3D textures or bold raised 3D medallion stamps from text prompts—or turn any uploaded photo into a 3D depth relief—using free-tier Cloudflare Workers AI (FLUX.1 Schnell & FLUX.2 Klein 4B), Local Ollama, Google Gemini, OpenAI, Pollinations.ai, or Hugging Face.
- **Installed OrcaSlicer Texture Packs Auto-Scan**: Automatically discovers your installed local and Orca Cloud texture packs and lets you apply any pack texture directly in 3D with one click, plus optional custom folder support.
- **Personal Texture Library (#37+)**: Save your favorite AI heightmaps, stamps, and custom PNGs permanently in a local library that survives plugin updates—complete with your saved projection and smoothing preset.
- **Smarter Stamp & Seamless Engine**: Auto-Fit Stamp with a 12% chamfer-safe margin prevents edge clipping on boxes and coasters, while Auto-Seamless edge blending and FDM Smooth (`0.0–3.0 px`) keep every relief clean and printable.
- **Native Plugins Configuration & One-Dialog Permissions**: Configure AI providers, auto-save folders, extra texture pack folders, theme, and language directly in **Plugins → Configuration**, with a single upfront permission prompt on activation.

### Core Features
- **36 Volumetric 3D Procedural Textures**: Wood Grain, Tree Bark, Pebble Leather, Chiseled Stone, Cast Concrete, Hammered Metal, Diamond Knurling, Tactical Stipple, Fluted Ribs, Hex Honeycomb, Organic Voronoi, Carbon Twill, Dragon Scales, Water Ripples, 3D Fuzzy Skin, and more—evaluated in true 3D space with zero UV seams.
- **Custom Image & Logo Projections**: 3D Wrap, 360° Cylinder Wrap, Top Stamp, and Front Stamp with Auto-Fit or manual scale up to `200 mm`, rotation, auto-contrast, and white-background auto-invert.
- **Conformal Manifold Subdivision**: Automatically refines coarse meshes into smooth, watertight displacement geometry (`0 open edges`) up to Ultra (200k tris).
- **FDM-Safe First Layer Protection**: Keeps the `Z = 0` build-plate bottom flat with an adjustable fade margin for reliable PEI bed adhesion.
- **Interactive WebGL 3D Studio & Printer-Preserving Export**: Orbit, zoom, compare Before/After, and export printer-preserving `.3MF` or binary `.STL` files in 7 languages (`EN`, `PT`, `ES`, `DE`, `FR`, `ZH`, `JA`).

---

If this plugin saves you time or helps your prints look better, consider supporting development on [Ko-fi](https://ko-fi.com/sevenlabs3d).

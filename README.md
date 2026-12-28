# Surface Texture Studio

**Zero-Download Procedural 3D Mesh Displacer & Custom Heightmap Stamp Studio for OrcaSlicer 2.5+.**

Apply true, watertight, print-ready 3D surface textures—Wood Grain, Pebble Leather, Chiseled Stone, Cast Concrete, Woven Fabric, Diamond Knurling, Organic Voronoi, Water Ripples, Fuzzy Skin 3D, or your own PNG/JPG/WebP Heightmaps & Logo Stamps—directly to any `.STL` or `.3MF` model (or 6 built-in watertight starter shapes) inside OrcaSlicer with zero external downloads.

## Key Features

- **Conformal Manifold Subdivision**: Adaptive longest-edge splitting adds triangle density smoothly where needed while guaranteeing `0 open edges` and `0 T-junctions` on watertight meshes.
- **36 True 3D Volumetric Procedural Textures**: Seam-free 3D triplanar / volumetric noise (`Wood Grain`, `Pebble Leather`, `Chiseled Stone`, `Cast Concrete`, `Woven Fabric`, `Diamond Knurling`, `Organic Voronoi`, `Water Ripples`, `Fuzzy Skin 3D`)—no UV seams or stretching on curved surfaces.
- **Custom PNG/JPG/WebP Heightmap & Logo Stamp Mode**: Upload any grayscale heightmap or black-and-white logo and project it via `3D Wrap` (Nyquist anti-aliased mirror-wrap), `Top Stamp`, or `Front Stamp` with auto-contrast, auto-invert for white-background logos, and emboss/deboss depth control.
- **Full Multi-Object `.3MF` Scene Support**: Accurately applies `<component>` and `<build><item>` affine transforms when importing multi-part `.3MF` kits.
- **FDM-Safe Bed & Overhang Masking**: Automatically locks the `Z = 0` build-plate contact face flat for rock-solid first-layer adhesion, with adjustable bottom fade margin.
- **6 Built-In Pole-Free Starter Shapes**: Test and create right away without uploading a file—`Cylinder`, `Tapered Planter`, `Rounded Box`, `Coaster`, `Tool Grip`, and `Flat-Bottom Sphere`.
- **Interactive WebGL 3D Viewport**: Smooth orbit/zoom inspection with zero-hole binary mesh streaming, real-time **Before / After** comparison toggle, and live watertight telemetry.
- **Printer-Preserving Export**: Export directly to the OrcaSlicer build plate (or an optional custom export folder configured in Settings) as printer-preserving `.3MF` (preserving your active printer, bed, and filament presets) or binary `.STL`.
- **7-Language Interface**: English, Português (BR), Español, Deutsch, Français, 中文, and 日本語.

## Installation

1. Open **OrcaSlicer 2.5+** and install **Surface Texture Studio** from **Orca Cloud** (or place `surface_texture_studio_any.py` in your OrcaSlicer plugins directory).
2. Launch it from **Extensions -> Surface Texture Studio**.
3. Load any `.STL` / `.3MF` file (or pick a built-in starter shape), choose a procedural texture or upload a custom heightmap/logo, tune depth/scale/detail, and export `.3MF` or `.STL`.

## License

MIT License — see [LICENSE](LICENSE).

---

If this plugin saves you time or helps your 3D printing projects, consider supporting ongoing open-source development on [Ko-fi](https://ko-fi.com/sevenlabs3d).

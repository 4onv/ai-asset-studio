# External software and credits

AI Asset Studio is an independent Blender add-on. Its GPL-3.0-or-later license covers the add-on. The following projects, models and environments are installed separately. Their authors retain their rights. No endorsement is implied.

* [Blender](https://www.blender.org/about/license/) provides the host and Python API.
* [TRELLIS Studio](https://github.com/yoslo59/TRELLIS-Studio) by yoslo59 provides the Windows worker. Its original code is MIT licensed. See its third-party notices for dependencies including Meta DINOv3, which has separate use conditions.
* [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) by Microsoft provides the 3D model and pipeline under MIT.
* Optional scale estimation uses a separately configured RealScale helper and [MoGe](https://github.com/microsoft/MoGe). Check the license for the specific checkpoint.
* Optional refinement uses [UltraShape](https://github.com/PKU-YuanGroup/UltraShape-1.0/blob/main/LICENSE) and a Python environment from a separate SAM 3D installation. No SAM model is included.
* Optional painting uses [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE) and separate Blender helper scripts.

The linked UltraShape and Hunyuan licenses include territorial limits excluding the EU, UK and South Korea. Review the full terms for your location and use before installing or enabling either. Other components, weights and input images have their own terms. No model, backend runtime, reference image or generated asset is distributed in this release.

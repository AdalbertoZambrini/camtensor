camtensor @VERSION@ (@PLATFORM@)
https://github.com/AdalbertoZambrini/camtensor

Contents
  camtensor[.exe]      command line tool: probe, run, serve, bench, devices, client
  lib/                 C library (camtensor_c), shared
  include/camtensor.h  C header
  LICENSE, NOTICE

Quick start
  camtensor caps
  camtensor probe rtsp://user:pass@camera/stream
  camtensor bench rtsp://camera/stream --streams 16 --dtype f16
  camtensor serve --config pipeline.yaml --token-file token.txt

Requirements
  RTSP cameras need nothing else. NVIDIA decoding and preprocessing use the
  installed NVIDIA driver (Maxwell or newer GPU); without a GPU it runs on
  the CPU.

  Video files (file:) and webcams (device:) need FFmpeg 6 to 8 shared
  libraries, which are not bundled:
    Windows  download a "shared" build (e.g. https://github.com/BtbN/FFmpeg-Builds/releases,
             ffmpeg-n8.1-latest-win64-lgpl-shared) and set
             CAMTENSOR_FFMPEG_DIR to its bin folder.
    Linux    install the system packages, e.g. apt install ffmpeg.

Documentation: https://github.com/AdalbertoZambrini/camtensor#readme

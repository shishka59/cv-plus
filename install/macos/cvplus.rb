class Cvplus < Formula
  desc "Suite of 29 interactive OpenCV, DSP, Signal & ML parameter tuners"
  homepage "https://github.com/OWNER/cvplus"
  url "https://github.com/OWNER/cvplus/archive/refs/tags/v1.0.0.tar.gz"
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"
  license "MIT"

  depends_on "opencv"
  depends_on "pillow"
  depends_on "python-tk@3.12"
  depends_on "python@3.12"

  def install
    libexec.install "main.py", "_common.py", "canny.py", "hsv_picker.py", "шпора.py", "extra"
    libexec.install "road.jpg" if File.exist?("road.jpg")
    (bin/"cvplus").write <<~EOS
      #!/bin/bash
      exec "#{Formula["python@3.12"].opt_bin}/python3.12" "#{libexec}/main.py" "$@"
    EOS
  end

  test do
    assert_match "cv+ 1.0.0", shell_output("#{bin}/cvplus --version")
  end
end

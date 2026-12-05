# Security Policy

## Supported Versions

Only the latest state of the `main` branch is actively maintained and receives security updates. Please ensure you are running the most recent commit and updated dependencies.

| Version / Branch | Supported          |
| ---------------- | ------------------ |
| `main` (latest)  | :white_check_mark: |
| Older commits    | :x:                |

## Scope of Security Concerns

Because this repository relies on Python web frameworks (such as Gradio), PyTorch, and external Hugging Face model weights, we particularly welcome reports regarding:

* **Arbitrary Code Execution (ACE):** Vulnerabilities related to unsafe model deserialization (e.g., unsafe `pickle` loading instead of `safetensors`) or malicious LoRA adapter handling.
* **Web UI & Input Handling:** Cross-Site Scripting (XSS), Server-Side Request Forgery (SSRF), or file upload vulnerabilities within the Gradio interface.
* **Dependency Vulnerabilities:** Critical security flaws in core libraries (`torch`, `diffusers`, `transformers`, `gradio`, `huggingface_hub`).

*Note: Please do not report issues related to AI-generated image outputs or upstream base model weights (`Qwen/Qwen-Image-Edit-2509`) here; those should be directed to the upstream model authors.*

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please report them privately using one of the following methods:

1. **GitHub Private Vulnerability Reporting (Preferred):** Go to the **Security** tab of this repository, click **Advisories**, and select **Report a vulnerability** to open a private draft advisory.
2. **Direct Contact:** If private reporting is unavailable, please reach out directly via the contact information listed on the [@tabrezahmed51](https://github.com) GitHub profile.

### What to Include in Your Report

To help triage and resolve the issue quickly, please include:
* A clear description of the vulnerability and its potential impact.
* Step-by-step instructions or a Proof of Concept (PoC) to reproduce the issue.
* Your environment details (OS, Python version, GPU/CUDA setup, and package versions).

### Response Timeline

* **Acknowledgment:** You can expect an initial response acknowledging your report within **48 to 72 hours**.
* **Updates:** We will keep you informed as we investigate and work on a fix.
* **Disclosure:** Once a patch is ready and merged into `main`, we will coordinate public disclosure with you and credit your contribution if desired.

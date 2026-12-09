# Setup Instructions

Please complete the following setup steps **before the workshop**. We will use Python, machine learning tools, and some C++ code during the practical exercises. Having everything installed beforehand will give you more time to work on the exercises.

If you have access to a cluster, you can also set up the environment there. The instructions below are for a local installation on your laptop or desktop computer.

---

# 1. Install Miniconda

We recommend using **Miniconda** to manage Python environments. I have created a conda environment for the workshop that contains all the necessary packages. To install the provided environment, you will need to install Miniconda first.


1. [Download Miniconda](https://www.anaconda.com/download/success) for your operating system

2. Follow the installation instructions from the official documentation and restart your terminal afterwards.



---

# 2. Verify the Installation

Open a terminal (or Anaconda Prompt on Windows) and run:

```bash
conda --version
```

You should see output similar to:

```text
conda 25.x.x
```

---

# 3. Download the Workshop Files

Download the workshop repository from GitHub. You can either clone the repository using Git:

```bash
git clone git@github.com:aimeefreiberg/AIErrorOccupancy_workshop.git
```

or download the ZIP archive from [GitHub website](https://github.com/aimeefreiberg/AIErrorOccupancy_workshop) and extract it.

Navigate to the workshop directory:

```bash
cd AIErrorOccupancy_workshop
```

---

# 4. Create the Workshop Environment

The workshop repository contains a Conda environment file:

```text
environment.yml
```

Create the environment using:

```bash
conda env create -f environment.yml
```

This may take several minutes and will install all needed packages.

---

# 5. Activate the Environment

Activate the environment:

```bash
conda activate ADJUST NAME
```

Replace `camtrapai` with the environment name specified in `environment.yml` if it differs.

Verify that Python is available:

```bash
python --version
```

---

# 6. Install a C++ Compiler

ADJUST THIS PART: IDK THE OFFICIAL WAY TO INSTALL COMPILERS ON DIFFERENT OS. The afternoon workshop exercises involve compiling and running C++ code.

The afternoon workshop exercises involve compiling and running C++ code.

## Windows

Install: ASK PAUL HOW TO INSTALL ? 

### Option A (recommended)

Visual Studio Community

Download:

https://visualstudio.microsoft.com/downloads/

During installation select:

- Desktop development with C++
- MSVC compiler tools
- CMake tools

After installation, open:

```text
Developer PowerShell for Visual Studio
```

Verify installation:

```bash
cl
```

### Option B

MSYS2:

https://www.msys2.org/

Install GCC:

```bash
pacman -S mingw-w64-ucrt-x86_64-gcc
```

---

## macOS

Install Apple's command line tools:

```bash
xcode-select --install
```

Verify installation:

```bash
clang++ --version
```

---

## Linux

Ubuntu/Debian:

```bash
sudo apt update
sudo apt install build-essential
```

Verify installation:

```bash
g++ --version
```

---

# 7. To Test C++ Compilation

Create a file named `test.cpp`:

```cpp
#include <iostream>

int main() {
    std::cout << "Hello workshop!" << std::endl;
    return 0;
}
```

Compile it:

```bash
g++ test.cpp -o test
```

Run it:

```bash
./test
```

Expected output:

```text
Hello workshop!
```

Windows users with Visual Studio can instead run:

```bash
cl test.cpp
test.exe
```

---

# Troubleshooting

If you encounter installation problems before the workshop:

1. Usually LLMs like ChatGPT or Copilot are quite good at installing standard libraries. You can try asking them for help.

2. If you are still stuck, you can contact me via my email: aimee.freiberg{at}gmail.com. Send me detailed information of what is not working and I will try to help you. 

Please complete the setup and tests before attending the workshop so you can get the most out of the workshop.

# 8. Exercise Data 

UPDATE LINK

I have provided a small dataset for the workshop exercises. You can download it from [SwitchDrive](https://zenodo.org/record/1000000) (DOI: 10.5281/zenodo.1000000). The dataset contains images and annotations that we will use in the exercises, so it may need some time to download.
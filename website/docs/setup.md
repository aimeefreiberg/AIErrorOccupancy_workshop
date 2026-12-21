# Setup Instructions

Please complete the following setup steps **before the workshop**. We will use Python, machine learning tools, and some C++ code during the practical exercises. Having everything installed beforehand will give you more time to work on the exercises.

If you have access to a cluster, you can also set up the environment there. The instructions below are for a local installation on your laptop or desktop computer.

---

# For the morning workshop:

# 1. Install Miniconda

I recommend using **Miniconda** to manage the Python environment. I have created a conda environment for the workshop that contains all the necessary packages. To install the provided environment, you will need to install Miniconda first.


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
conda activate ISEC_Workshop
```


Verify that Python is available:

```bash
python --version
```

---


# For the afternoon exercises: 

# 6. Install a C++ Compiler

The afternoon workshop exercises involve compiling and running C++ code using CMake.

## Windows

Install MSYS2:

https://www.msys2.org/

Open the UCRT64 terminal and install GCC, CMake and Make:

```bash
pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-make
```

Verify installation:

```bash
g++ --version
cmake --version
mingw32-make --version
```

---

## macOS

Install Apple's command line tools:
```bash
xcode-select --install
```

Install CMake using Homebrew:
```bash
brew install cmake
```

Verify installation:
```bash
clang++ --version
cmake --version
make --version
```
---

## Linux

Ubuntu/Debian:

```bash
sudo apt update
sudo apt install build-essential cmake
```

Verify installation:
```bash
g++ --version
cmake --version
make --version
```
---

## Compile the workshop tool

Once the compiler and build tools are installed, download the bitbucket repository [Leopard](https://bitbucket.org/wegmannlab/leopard/src/master/). 

Navigate to the project directory with

```bash
 cd Leopard
```


and run:

```bash
mkdir build
cd build
cmake ..
make
```

Note: On Windows with MSYS2, use mingw32-make instead of make.


---

# Troubleshooting

If you encounter installation problems before the workshop:

1. Usually LLMs like ChatGPT or Copilot are quite good at installing standard libraries. You can try asking them for help.

2. If you are still stuck, you can contact me via my email: aimee.freiberg{at}gmail.com. Send me detailed information of what is not working and I will try to help you. 

Please complete the setup and tests before attending the workshop so you can get the most out of the workshop.

# 8. Exercise Data 

I have provided a small dataset for the workshop exercises. You can download it from [SwitchDrive](https://drive.switch.ch/index.php/s/Ysdo4SBwm7KcLKP). The dataset contains images and plots that we will use in the exercises, so it may need some time to download. 
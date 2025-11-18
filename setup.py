from setuptools import setup, find_packages

setup(
    name="covid_ct_predictor",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "flask>=2.0.1",
        "pydicom>=2.2.0",
        "numpy>=1.21.6",
        "pandas>=1.3.5",
        "opencv-python>=4.5.5.64",
        "scikit-learn>=1.0.2",
        "matplotlib>=3.5.2",
        "SimpleITK>=2.1.1",
        "scikit-image>=0.19.3",
        "tqdm>=4.64.0"
    ],
    author="LungVisionAI Team",
    author_email="info@lungvisionai.com",
    description="COVID-19 CT scan severity prediction package",
    keywords="covid-19, ct scan, machine learning, medical imaging",
    python_requires=">=3.8",
) 
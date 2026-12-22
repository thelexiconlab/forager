#!/usr/bin/env python
# encoding: utf-8

from setuptools import setup, find_packages
import re

VERSIONFILE="forager/_version.py"
verstrline = open(VERSIONFILE, "rt").read()
VSRE = r"^__version__ = ['\"]([^'\"]*)['\"]"
mo = re.search(VSRE, verstrline, re.M)
if mo:
    verstr = mo.group(1)
else:
    raise RuntimeError("Unable to find version string in %s." % (VERSIONFILE,))

setup(name='forager',
      version=verstr,
      description='Foraging methods for Semantic Memory Search',
      url='https://github.com/larryzhang95/forager',
      author='IU Cognitive Computing Laboratory',
      author_email='larzhang@iu.edu',
      keywords=['fluency', 'foraging','psychology','memory','cognitive modeling'],
      packages=['forager'],
      include_package_data=True,
      install_requires=['numpy>=1.23.2','scipy>=1.9.2','pandas>=1.5','tqdm>=4.64','nltk>=3.8','wordfreq>=3.1'],
      # gte: embedding new words (create_lexical_data.py, vocabulary additions) and the category check model;
      # use: embedding with USE; g2p_en, in both, pronounces new words that CMUdict does not have. Runs on shipped data need neither
      extras_require={
            'gte': ['sentence-transformers>=3.0', 'torch', 'g2p_en>=2.1'],
            'use': ['tensorflow', 'tensorflow-hub', 'g2p_en>=2.1'],
      },
      python_requires='>=3.11',
      zip_safe=False,
      classifiers=[
            'Programming Language :: Python :: 3.11',
            'Programming Language :: Python :: 3.12'
      ]
      )
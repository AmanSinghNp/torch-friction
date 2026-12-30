import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# pyproject.toml uses PEP 639 license metadata, which needs setuptools 77.0.3 or newer.
# That release declares Requires-Python >=3.9, so source builds need Python 3.9 or newer.
PEP639_SETUPTOOLS = (77, 0, 3)
PEP639_MIN_PYTHON = (3, 9)


def _version(text):
    return tuple(int(part) for part in text.split("."))


class TestPackaging(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as f:
            self.text = f.read()

    def test_advertised_pythons_are_consistent(self):
        requires = re.search(r'requires-python\s*=\s*">=\s*(\d+)\.(\d+)"', self.text)
        self.assertIsNotNone(requires)
        min_python = (int(requires.group(1)), int(requires.group(2)))

        classifiers = re.findall(r'"Programming Language :: Python :: (\d+)\.(\d+)"', self.text)
        self.assertTrue(classifiers)
        for major, minor in classifiers:
            self.assertGreaterEqual(
                (int(major), int(minor)),
                min_python,
                f"classifier {major}.{minor} is below requires-python",
            )

    def test_build_floor_is_installable_on_minimum_python(self):
        requires = re.search(r'requires-python\s*=\s*">=\s*(\d+)\.(\d+)"', self.text)
        min_python = (int(requires.group(1)), int(requires.group(2)))

        floor = re.search(r'"setuptools>=([\d.]+)"', self.text)
        self.assertIsNotNone(floor)
        if _version(floor.group(1)) >= PEP639_SETUPTOOLS:
            self.assertGreaterEqual(
                min_python,
                PEP639_MIN_PYTHON,
                "setuptools build floor needs Python 3.9 or newer; raise requires-python",
            )


if __name__ == "__main__":
    unittest.main()

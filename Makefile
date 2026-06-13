-include .env

SHELL = /bin/bash
PACKAGE_VERSION:=$(shell git describe --tags --abbrev=0 2>/dev/null || echo "0.1.0")
IMAGE_NAME=ai-agents-server

clean_dist:
	rm -rf dist *.egg-info

clean_tests:
	rm -rf .pytest_cache .tox .coverage htmlcov test_report.xml
	py3clean .

clean_mypy:
	rm -rf .mypy_cache

clean_ruff:
	rm -rf .ruff_cache

clean: clean_dist clean_mypy clean_tests clean_ruff

unit_test:
	poetry run pytest -v -p no:cacheprovider unit_tests

unit_test_w_coverage:
	poetry run pytest -v --junitxml=unit_test_report.xml --cov-report html --cov=agents_server unit_tests/

system_test: package
	poetry run pytest -v -p no:cacheprovider system_tests

system_test_w_coverage: package
	poetry run pytest -v --junitxml=system_test_report.xml --cov-report html --cov=agents_server system_tests/

test: unit_test system_test

package: clean_dist
	poetry build

mypy:
	poetry run mypy .

ruff:
	poetry run ruff format .
	poetry run ruff check . --fix

build_docker_image: package
	docker build -t $(IMAGE_NAME):$(PACKAGE_VERSION) .
	docker tag $(IMAGE_NAME):$(PACKAGE_VERSION) $(IMAGE_NAME):latest

run_docker_image:
	docker run --publish 8080:8080 --env-file .env $(IMAGE_NAME):latest

build_and_run_docker_image: build_docker_image run_docker_image

run:
	poetry run python -m agents_server.app

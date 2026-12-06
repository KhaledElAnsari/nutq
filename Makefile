# Common tasks. `make` lists them.
PORT ?= 8080

.PHONY: help demo demo-hf space build test ort stage-hf clean

help:
	@echo "make demo       run the demo with your local model files: http://localhost:$(PORT)/?models=local"
	@echo "make demo-hf    run the demo with the models from Hugging Face (once the nutq-tts repos exist)"
	@echo "make space      run the Hugging Face Space version (one voice)"
	@echo "make build      build dist/site and dist/space"
	@echo "make test       run the package and front end tests"
	@echo "make ort        fetch onnxruntime-web into every voice's web/vendor/ort/"
	@echo "make stage-hf   assemble the Hugging Face model repos in build/hf/"
	@echo "make clean      remove dist/ and build/"
	@echo "PORT=9000 make demo   to use another port"

demo:
	@tools/build-site.sh --local-models
	@printf "\n  open http://localhost:$(PORT)/?models=local   (Ctrl+C to stop)\n\n"
	@python3 tools/serve.py dist/site $(PORT)

demo-hf: build
	@printf "\n  open http://localhost:$(PORT)/   (Ctrl+C to stop)\n\n"
	@python3 tools/serve.py dist/site $(PORT)

space: build
	@printf "\n  open http://localhost:$(PORT)/   (Ctrl+C to stop)\n\n"
	@python3 tools/serve.py dist/space $(PORT)

build:
	@tools/build-site.sh

test:
	cd packages/nutq && npm test
	node --test voices/nipponjo/frontend/tokenize.test.js

ort:
	tools/fetch-ort.sh

stage-hf:
	tools/stage-hf.sh

clean:
	rm -rf dist build

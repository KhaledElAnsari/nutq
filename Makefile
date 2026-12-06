PORT ?= 8080

.PHONY: start clean

# Build the demo with your local model files and serve it.
start:
	@tools/build-site.sh --local-models
	@printf "\n  open http://localhost:$(PORT)/?models=local   (Ctrl+C to stop)\n\n"
	@python3 tools/serve.py dist/site $(PORT)

clean:
	rm -rf dist build

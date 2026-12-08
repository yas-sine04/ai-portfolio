.PHONY: install test test-network serve serve-http benchmark eval report docker inspect
install:
	pip install -e ../13-tool-agent -e ".[dev]"
test:            ## tests hors ligne (faux Open-Meteo, vrai client MCP en mémoire)
	python -m pytest -q
test-network:    ## quelques tests contre les vraies API
	python -m pytest -q -m network
serve:           ## transport stdio
	meteo-mcp
serve-http:      ## transport Streamable HTTP, http://127.0.0.1:8000/mcp
	meteo-mcp --http
benchmark:       ## vérités terrain par appels directs à l'API
	python -m meteo_mcp.benchmark
eval:            ## agent du projet 13 + outils MCP vs même modèle sans outils (serveur LLM requis)
	python -m meteo_mcp.evaluate
report:
	python -m meteo_mcp.evaluate --report-only
docker:
	docker build -t meteo-mcp .
inspect:         ## inspecteur officiel MCP (Node.js requis)
	npx @modelcontextprotocol/inspector meteo-mcp

# Build the real-data driver. app_fit.cpp includes the sampler engine study33.cpp.
# Use -O2: it is the optimisation level the reported fits were run with.
CXX      ?= c++
CXXFLAGS ?= -O2 -std=c++17

app_fit: app_fit.cpp study33.cpp sparse_spatial.hpp
	$(CXX) $(CXXFLAGS) -o app_fit app_fit.cpp

clean:
	rm -f app_fit

.PHONY: clean

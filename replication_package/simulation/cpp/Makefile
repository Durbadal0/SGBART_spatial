# Build the simulation engine and the RF/BKMR competitor binary (C++17, no external libraries).
#   make              -> ./study32      (engine: fit / predict / summarize / pdp)
#   make competitors  -> ./competitors  (random forest and BKMR comparators)
CXX      ?= c++
CXXFLAGS ?= -O2 -std=c++17 -Wall

all: study32

study32: study32.cpp
	$(CXX) $(CXXFLAGS) -o study32 study32.cpp

competitors: competitors.cpp study32.cpp
	$(CXX) $(CXXFLAGS) -o competitors competitors.cpp

clean:
	rm -f study32 competitors

.PHONY: all clean

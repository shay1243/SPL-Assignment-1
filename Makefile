# Makefile of the project
# co authored by Peleg Laufer and Shay
bin/server.o: bin/Server.o bin/Main.o bin/Model.o bin/MemoryBlock.o bin/GPU.o bin/Request.p bin/SchedulingPolicy.o
	g++ -o bin/server bin/*.o


bin/Server.o: src/Server.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Server.cpp -o bin/Server.o

bin/Main.o: src/Main.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Main.cpp -o bin/Main.o

bin/Model.o: src/Model.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Model.cpp -o bin/Model.o

bin/MemoryBlock.o: src/MemoryBlock.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/MemoryBlock.cpp -o bin/MemoryBlock.o

bin/GPU.o: src/GPU.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/GPU.cpp -o bin/GPU.o

bin/Request.o: src/Request.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/Request.cpp -o bin/Request.o

bin/SchedulingPolicy.o: src/SchedulingPolicy.cpp
	g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/SchedulingPolicy.cpp -o bin/SchedulingPolicy.o



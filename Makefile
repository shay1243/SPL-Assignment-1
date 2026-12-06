all: server

server: bin/MemoryBlock.o bin/Model.o bin/Request.o bin/GPU.o bin/SchedulingPolicy.o bin/Server.o bin/Main.o    
	@echo 'Building server'
	g++ bin/Main.o bin/Model.o bin/Request.o bin/Server.o bin/GPU.o bin/MemoryBlock.o bin/SchedulingPolicy.o -o bin/server
	@echo 'Finished building server'

test: bin/MemoryBlock.o bin/Model.o bin/Request.o bin/GPU.o bin/SchedulingPolicy.o bin/Server.o bin/Tests.o
	@echo 'Building tests'
	g++ bin/Tests.o bin/Model.o bin/Request.o bin/Server.o bin/GPU.o bin/MemoryBlock.o bin/SchedulingPolicy.o -o bin/test
	@echo 'Finished building tests'

bin/Main.o: src/Main.cpp
	@echo 'Building Main.o'
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude -o bin/Main.o src/Main.cpp
	@echo 'Finished building Main.o'

bin/Model.o: src/Model.cpp
	@echo 'Building Model.o'
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude -o bin/Model.o src/Model.cpp
	@echo 'Finished building Model.o'

bin/Server.o: src/Server.cpp
	@echo 'Building Server.o'
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude -o bin/Server.o src/Server.cpp
	@echo 'Finished building Server.o'

bin/GPU.o: src/GPU.cpp
	@echo 'Building GPU.o'
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude -o bin/GPU.o src/GPU.cpp
	@echo 'Finished building GPU.o'

bin/MemoryBlock.o: src/MemoryBlock.cpp
	@echo 'Building MemoryBlock.o'
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude -o bin/MemoryBlock.o src/MemoryBlock.cpp
	@echo 'Finished building MemoryBlock.o'

bin/Request.o: src/Request.cpp
	@echo 'Building Request.o'
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude -o bin/Request.o src/Request.cpp
	@echo 'Finished building Request.o'

bin/SchedulingPolicy.o: src/SchedulingPolicy.cpp
	@echo 'Building SchedulingPolicy.o'
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude -o bin/SchedulingPolicy.o src/SchedulingPolicy.cpp
	@echo 'Finished building SchedulingPolicy.o'

bin/Tests.o: tests/tests.cpp
	@echo 'Building Tests.o'
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude -o bin/Tests.o tests/tests.cpp
	@echo 'Finished building Tests.o'

clean:
	rm -f bin/*
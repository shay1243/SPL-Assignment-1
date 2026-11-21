all: server

server: clean bin/MemoryBlock.o bin/Model.o bin/Request.o bin/GPU.o bin/Server.o bin/Main.o    
	@echo 'Building server'
	g++ -o bin/server bin/Main.o bin/Model.o bin/Request.o bin/Server.o bin/GPU.o MemoryBlock.o
	@echo 'Finished building server'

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

clean:
	rm -f bin/*
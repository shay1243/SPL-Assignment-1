all: server

server: clean bin/Main.o bin/Model.o bin/Server.o bin/GPU.o
	@echo 'Building server'
	g++ -o bin/server bin/Main.o bin/Model.o bin/Server.o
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
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude -o bin/GPU.o src/GPU.o
	@echo 'Finished building GPU.o'

clean:
	rm -f bin/*
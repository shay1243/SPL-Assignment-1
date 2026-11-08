all: assignment

assignment: clean bin/Main.o bin/Model.o bin/Server.o
	@echo 'Building assignment'
	g++ -o bin/assignment bin/Main.o bin/Model.o bin/Server.o
	@echo 'Finished building assignment'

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

clean:
	rm -f bin/*
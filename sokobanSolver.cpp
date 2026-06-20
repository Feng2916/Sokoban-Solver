/*
[Sokoban Solver]
1. What problem I solved
    can't send states directly cuz there is vector in a state -> transfer stata to byte data
    some worker is still working while a worker find a solution -> use dummy to discard the rest of state
    * the problems haven't solved:
        this program is not stable enough cuz something i didn't do well in mpi transfer, i haven't find the reason
        it can't solved difficult map
2. how to run my program
    .
    |- sokobanSolver.cpp
    |- map.txt
    |- a.out

    create a file "map.txt" in the same path, and store the map you want to get the solution for
    mpicxx sokobanSolver.cpp
    mpirun -n N ./a.out  (the num N must large than 1)

    if the data in map.txt is not a valid map, this program outputs:
        Failed to load the map
    if successfully get the solution, you will see the output like this:
        Total step: 89
        Solution: RRDDDDRDDLLURDRULUUUUULLDRURDDDDRRRDRUUDLLLDDLLURDRULUUUULLDRURDDDRRRDRULLLDDLLURDRULURRR
        Search time: 0.401057 s
    o.w. you will see the output like this:
        No solution found
        Search time: 0.0468818 s
3. the speedup that I can achieved
    actually i don't know the speedup cuz i didn't implement a sokoban solver without mpi
    i guess the speedup < 1 while solving very easy map, cuz of data sending and receiving between worker and master
    speedup > 1 while solving medium difficulty map
*/

#include <mpi.h>
#include <vector>
#include <string>
#include <queue>
#include <unordered_set>
#include <cmath>
#include <iostream>
#include <algorithm>
#include <fstream>
#include <cstring>
#include <unistd.h>
#include <random>
#include <cassert>

using std::vector;
using std::string;
using std::pair;
using std::priority_queue;
using std::unordered_set;
using std::queue;
using std::ifstream;
using std::mt19937_64;
using std::abs;
using std::sort;
using std::max;
using std::min;
using std::endl;
using std::cout;

const char WALL = '#';
const char GOAL = '.';
const char BOX = '$';
const char BOXONGOAL = '*';
const char PLAYER = '@';
const char PLAYERONGOAL = '+';
const char FLOOR = ' ';

const int MSG_STATE = 10;
const int MSG_STOPSIGNAL = 20;
const int MSG_SOLUTION = 30;
const int MSG_IDLE_REPORT = 40;
const int MSG_COUNTER_INC = 50;
const int MSG_COUNTER_DEC = 60;
const int MAXN = 100;

unsigned long long boxTable[MAXN][MAXN];
unsigned long long playerTable[MAXN][MAXN];

int dx[] = {0, 0, -1, 1};
int dy[] = {-1, 1, 0, 0};
char dirs[] = {'U', 'D', 'L', 'R'};

struct Point {
    int x, y;

    bool operator== (const Point &point) const { 
        return x == point.x && y == point.y; 
    }

    bool operator< (const Point &point) const { 
        return (y == point.y)? (x < point.x): (y < point.y); 
    }
};

struct State {
    Point player;
    int numOfBoxes;
    vector <Point> boxes;
    int stepCnt;
    string path;

    bool operator== (const State &state) const {
        return player == state.player && numOfBoxes == state.numOfBoxes && boxes == state.boxes;
    }
};

struct CompareState {
    bool operator() (const pair <int, State> &a, const pair <int, State> &b) { 
        return a.first > b.first; 
    }
};

bool hasBox (const State &cur, int x, int y) {
    for (const Point &b: cur.boxes) { 
        if (b.x == x && b.y == y) 
            return 1; 
    }

    return 0;
}

void updateBoxPosition (State &next, int oldx, int oldy, int newx, int newy) {
    for (Point &box: next.boxes) {
        if (box.x == oldx && box.y == oldy) { 
            box.x = newx; 
            box.y = newy; 
            break; 
        }
    }

    sort (next.boxes.begin(), next.boxes.end());
}

// assign a random num to every state
void initZobrist () {
    mt19937_64 rng (1337);

    for (int i = 0; i < MAXN; ++i) {
        for (int j = 0; j < MAXN; ++j) {
            boxTable[i][j] = rng();
            playerTable[i][j] = rng();
        }
    }
}

unsigned long long getStateHash (const State &state) {
    unsigned long long hash = playerTable[state.player.x][state.player.y];

    for (const Point &box: state.boxes) { 
        hash ^= boxTable[box.x][box.y]; 
    }

    return hash;
}

// serialize state and send byte data
void sendSingleState (const State &state, int dest, int tag, MPI_Comm comm) {
    int pathLength = state.path.size();
    int header[5] = {state.player.x, state.player.y, state.numOfBoxes, state.stepCnt, pathLength};
    size_t boxesSize = state.numOfBoxes*sizeof(Point);
    size_t totalSize = sizeof(header)+boxesSize+pathLength;

    vector <char> buffer (totalSize);
    memcpy (buffer.data(), header, sizeof(header));

    if (boxesSize) 
        memcpy (buffer.data()+sizeof(header), state.boxes.data(), boxesSize);
    if (pathLength) 
        memcpy (buffer.data()+sizeof(header)+boxesSize, state.path.c_str(), pathLength);

    MPI_Send (buffer.data(), totalSize, MPI_BYTE, dest, tag, comm);
}

// recv byte data and deserialize data to state
State recvSingleState (int source, int tag, MPI_Comm comm, MPI_Status &status) {
    State state;
    int count;
    MPI_Probe (source, tag, comm, &status);
    MPI_Get_count (&status, MPI_BYTE, &count);

    vector <char> buffer(count);
    MPI_Recv (buffer.data(), count, MPI_BYTE, source, tag, comm, &status);

    int header[5];
    memcpy (header, buffer.data(), sizeof(header));
    state.player.x = header[0]; 
    state.player.y = header[1];
    state.numOfBoxes = header[2]; 
    state.stepCnt = header[3];
    int pathLength = header[4];

    state.boxes.resize (state.numOfBoxes);
    size_t boxesSize = state.numOfBoxes*sizeof(Point);

    if (boxesSize)
        memcpy (state.boxes.data(), buffer.data()+sizeof(header), boxesSize);
    if (pathLength) 
        state.path.assign (buffer.data()+sizeof(header)+boxesSize, pathLength);
    else
        state.path = "";

    return state;
}

// detect corner/corridor deadlock
void getDeadlockMap (const vector <string> &map, int height, int width, const vector <Point> &goals, vector <vector <bool>> &mapDeadlock) {
    mapDeadlock.assign (height, vector <bool> (width, 0));

    auto checkGoal = [&](int x, int y) {
        for (const Point &g: goals) { 
            if (g.x == x && g.y == y) 
                return 1; 
        }

        return 0;
    };

    // corner
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (map[y][x] == WALL || checkGoal(x, y))
                continue;

            bool u = (y-1 < 0 || map[y-1][x] == WALL);
            bool d = (y+1 >= height || map[y+1][x] == WALL);
            bool l = (x-1 < 0 || map[y][x-1] == WALL);
            bool r = (x+1 >= width || map[y][x+1] == WALL);

            if ((u && l) || (u && r) || (d && l) || (d && r))
                mapDeadlock[y][x] = 1;
        }
    }

    for (int y = 1; y < height-1; ++y) {
        for (int x = 1; x < width-1; ++x) {
            if (map[y][x] == WALL)
                continue;

            // corridor
            if (map[y-1][x] == WALL && map[y+1][x] == WALL) {
                int tx = x;
                bool hasGoalInCorridor = 0;
                vector <Point> corridorNodes;

                while (tx < width-1 && map[y][tx] != WALL && map[y-1][tx] == WALL && map[y+1][tx] == WALL) {
                    if (checkGoal(tx, y))
                        hasGoalInCorridor = 1;
                    
                    corridorNodes.push_back({tx, y});
                    ++tx;
                }

                if (!hasGoalInCorridor && (map[y][tx] == WALL || mapDeadlock[y][tx])) {
                    for (const auto &p: corridorNodes)
                        mapDeadlock[p.y][p.x] = 1;
                }
            }

            if (map[y][x-1] == WALL && map[y][x+1] == WALL) {
                int ty = y;
                bool hasGoalInCorridor = 0;
                vector <Point> corridorNodes;

                while (ty < height-1 && map[ty][x] != WALL && map[ty][x-1] == WALL && map[ty][x+1] == WALL) {
                    if (checkGoal(x, ty))
                        hasGoalInCorridor = 1;
                    
                    corridorNodes.push_back({x, ty});
                    ++ty;
                }

                if (!hasGoalInCorridor && (map[ty][x] == WALL || mapDeadlock[ty][x])) {
                    for (const auto &p: corridorNodes)
                        mapDeadlock[p.y][p.x] = 1;
                }
            }
        }
    }
}

// detect 2x2 box deadlock
bool isDynamicDeadlock (int bx, int by, const State &state, const vector <string> &map, const vector <Point> &goals) {
    auto checkGoal = [&](int x, int y) {
        for (const Point &g: goals) { 
            if (g.x == x && g.y == y) 
                return 1; 
        }

        return 0;
    };

    if (checkGoal (bx, by))
        return 0;

    int directions[4][2] = {{0,-1}, {0,1}, {-1,0}, {1,0}};

    for (int i = 0; i < 4; ++i) {
        int nx = bx+directions[i][0];
        int ny = by+directions[i][1];

        if (hasBox (state, nx, ny) && !checkGoal (nx, ny)) {
            if (i >= 2) {
                if ((map[by-1][bx] == WALL && map[ny-1][nx] == WALL) || (map[by+1][bx] == WALL && map[ny+1][nx] == WALL))
                    return 1;
            }
            else {
                if ((map[by][bx-1] == WALL && map[ny][nx-1] == WALL) || (map[by][bx+1] == WALL && map[ny][nx+1] == WALL))
                    return 1;
            }
        }
    }

    return 0;
}

// manhattan dist
int heuristic (const State &state, const vector <Point> &goals) {
    int h = 0;

    for (int i = 0; i < state.numOfBoxes; ++i) {
        int minDist = 1e9;

        for (const Point &goal: goals) {
            int dist = abs (state.boxes[i].x-goal.x)+abs (state.boxes[i].y-goal.y);
            if (dist < minDist)
                minDist = dist;
        }

        h += minDist;
    }

    return h;
}

void getNextState (const State &cur, const vector <string> &map, const vector <vector <bool>> &mapDeadlock, const vector<Point> &goals, vector <State> &nextStates) {
    for (int i = 0; i < 4; ++i) {
        int newx = cur.player.x+dx[i];
        int newy = cur.player.y+dy[i];

        if (newy < 0 || newy >= (int) map.size() || newx < 0 || newx >= (int) map[newy].size())
            continue;

        if (map[newy][newx] != WALL && !hasBox (cur, newx, newy)) {
            State next = cur;
            next.player = {newx, newy};
            ++next.stepCnt;
            next.path += dirs[i];
            nextStates.push_back (next);
        }
        else if (hasBox (cur, newx, newy)) {
            int boxNewx = newx+dx[i];
            int boxNewy = newy+dy[i];

            if (boxNewy < 0 || boxNewy >= (int) map.size() || boxNewx < 0 || boxNewx >= (int) map[boxNewy].size())
                continue;

            if (map[boxNewy][boxNewx] != WALL && !hasBox (cur, boxNewx, boxNewy)) {
                if (mapDeadlock[boxNewy][boxNewx])
                    continue;

                State next = cur;
                next.player = {newx, newy};
                updateBoxPosition (next, newx, newy, boxNewx, boxNewy);

                if (isDynamicDeadlock (boxNewx, boxNewy, next, map, goals))
                    continue;

                ++next.stepCnt;
                next.path += dirs[i];
                nextStates.push_back (next);
            }
        }
    }
}

void master (int size, State &startState, const vector <Point> &goals) {
    sort (startState.boxes.begin(), startState.boxes.end());

    unsigned long long startHash = getStateHash(startState);
    int targetWorker = (startHash%(size-1))+1;

    long long totalInflight = 1;
    sendSingleState (startState, targetWorker, MSG_STATE, MPI_COMM_WORLD);

    bool finished = 0;
    string finalPath = "";
    int totalSteps = 0;

    while (!finished) {
        if (totalInflight <= 0) {
            finished = 1;
            break;
        }

        MPI_Status status;
        int flag = 0;
        MPI_Iprobe (MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag, &status);

        if (flag) {
            if (status.MPI_TAG == MSG_SOLUTION) {
                int payload[2];
                MPI_Recv (payload, 2, MPI_INT, status.MPI_SOURCE, MSG_SOLUTION, MPI_COMM_WORLD, &status);
                totalSteps = payload[0];
                int pathLen = payload[1];

                vector <char> pathBuf (pathLen + 1, 0);
                MPI_Recv (pathBuf.data(), pathLen, MPI_CHAR, status.MPI_SOURCE, MSG_SOLUTION, MPI_COMM_WORLD, &status);
                finalPath = string(pathBuf.data(), pathLen);

                finished = 1;
                break;
            }
            else if (status.MPI_TAG == MSG_COUNTER_INC) {
                int count;
                MPI_Recv (&count, 1, MPI_INT, status.MPI_SOURCE, MSG_COUNTER_INC, MPI_COMM_WORLD, &status);
                totalInflight += count;
            }
            else if (status.MPI_TAG == MSG_COUNTER_DEC) {
                int count;
                MPI_Recv (&count, 1, MPI_INT, status.MPI_SOURCE, MSG_COUNTER_DEC, MPI_COMM_WORLD, &status);
                totalInflight -= count;
            }
        }
        else {
            usleep (10);
        }
    }

    for (int i = 1; i < size; ++i) {
        int stop = 1;
        MPI_Send (&stop, 1, MPI_INT, i, MSG_STOPSIGNAL, MPI_COMM_WORLD);
    }

    MPI_Barrier (MPI_COMM_WORLD);

    while (true) {
        MPI_Status status;
        int flag = 0;
        MPI_Iprobe (MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag, &status);
        if (!flag)
            break;

        int count;
        MPI_Get_count (&status, MPI_BYTE, &count);

        if (count < 0)
            count = 0;
        
        vector <char> dummyBuf(count + 1);
        MPI_Recv (dummyBuf.data(), count, MPI_BYTE, status.MPI_SOURCE, status.MPI_TAG, MPI_COMM_WORLD, &status);
    }

    if (!finalPath.empty()) {
        cout << "Total step: " << totalSteps << endl;
        cout << "Solution: " << finalPath << endl;
    }
    else {
        cout << "No solution found" << endl;
    }
}

void Worker (int rank, int size, const vector <string> &map, const vector <vector <bool>> &mapDeadlock, const vector <Point> &goals) {
    priority_queue <pair <int, State>, vector <pair <int, State>>, CompareState> openList;
    unordered_set <unsigned long long> closedList;
    closedList.reserve (4194304);

    bool stopReceived = 0;

    while (!stopReceived) {
        while (1) {
            int flag = 0;
            MPI_Status status;
            MPI_Iprobe (MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag, &status);

            if (!flag)
                break;

            if (status.MPI_TAG == MSG_STOPSIGNAL) {
                int dummy;
                MPI_Recv (&dummy, 1, MPI_INT, status.MPI_SOURCE, MSG_STOPSIGNAL, MPI_COMM_WORLD, &status);
                stopReceived = 1;
                break;
            }
            else if (status.MPI_TAG == MSG_STATE) {
                State incoming = recvSingleState (status.MPI_SOURCE, MSG_STATE, MPI_COMM_WORLD, status);
                unsigned long long hash = getStateHash (incoming);

                if (closedList.find(hash) == closedList.end()) {
                    int currentF = (int) (incoming.stepCnt)+(int) (heuristic(incoming, goals));
                    openList.push ({currentF, incoming});
                }
                else {
                    int dec = 1;
                    MPI_Send (&dec, 1, MPI_INT, 0, MSG_COUNTER_DEC, MPI_COMM_WORLD);
                }
            }
        }

        if (stopReceived)
            break;

        if (!openList.empty()) {
            State cur = openList.top().second;
            openList.pop();
            unsigned long long curHash = getStateHash (cur);

            if (closedList.find (curHash) != closedList.end()) {
                int dec = 1;
                MPI_Send (&dec, 1, MPI_INT, 0, MSG_COUNTER_DEC, MPI_COMM_WORLD);
                continue;
            }

            closedList.insert(curHash);

            if (!heuristic (cur, goals)) {
                int payload[2] = {cur.stepCnt, (int) cur.path.size()};
                MPI_Send (payload, 2, MPI_INT, 0, MSG_SOLUTION, MPI_COMM_WORLD);
                MPI_Send (cur.path.c_str(), cur.path.size(), MPI_CHAR, 0, MSG_SOLUTION, MPI_COMM_WORLD);

                int dec = 1;
                MPI_Send (&dec, 1, MPI_INT, 0, MSG_COUNTER_DEC, MPI_COMM_WORLD);
                continue;
            }

            vector <State> nextStates;
            getNextState (cur, map, mapDeadlock, goals, nextStates);

            int numGenerated = nextStates.size();

            if (numGenerated > 0) {
                MPI_Send (&numGenerated, 1, MPI_INT, 0, MSG_COUNTER_INC, MPI_COMM_WORLD);
            }

            for (const auto &next: nextStates) {
                unsigned long long nextHash = getStateHash (next);
                int targetRank = (nextHash%(size-1))+1;

                if (targetRank == rank) {
                    if (closedList.find (nextHash) == closedList.end()) {
                        int currentF = (int) (next.stepCnt) + (int) (heuristic(next, goals));
                        openList.push ({currentF, next});
                    }
                    else {
                        int dec = 1;
                        MPI_Send (&dec, 1, MPI_INT, 0, MSG_COUNTER_DEC, MPI_COMM_WORLD);
                    }
                }
                else {
                    sendSingleState (next, targetRank, MSG_STATE, MPI_COMM_WORLD);
                }
            }

            int dec = 1;
            MPI_Send (&dec, 1, MPI_INT, 0, MSG_COUNTER_DEC, MPI_COMM_WORLD);
        }
        else {
            usleep (10);
        }
    }

    MPI_Barrier (MPI_COMM_WORLD);

    for (int drainLoop = 0; drainLoop < 500; ++drainLoop) {
        int flag = 0;
        MPI_Status status;
        MPI_Iprobe (MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag, &status);

        if (!flag) { 
            usleep (10); 
            continue; 
        }

        if (status.MPI_TAG == MSG_STATE) {
            State dummyState = recvSingleState (status.MPI_SOURCE, MSG_STATE, MPI_COMM_WORLD, status);
        } else {
            int count;
            MPI_Get_count (&status, MPI_BYTE, &count);

            if (count < 0)
                count = 0;

            vector <char> dummyBuf (count+1);
            MPI_Recv (dummyBuf.data(), count, MPI_BYTE, status.MPI_SOURCE, status.MPI_TAG, MPI_COMM_WORLD, &status);
        }
    }
}

// load the map stored in map.txt
bool loadMap (vector <string> &map, State &startState, vector <Point> &goals) {
    ifstream infile ("map.txt");

    if (!infile.is_open())
        return 0;

    string line;
    vector <string> rawLines;
    int maxWidth = 0;

    while (getline (infile, line)) {
        rawLines.push_back (line);
        maxWidth = max (maxWidth, (int) line.size());
    }

    infile.close();

    if (rawLines.empty())
        return 0;

    for (string &l: rawLines) {
        if ((int) l.length() < maxWidth)
            l.append (maxWidth-l.length(), ' ');

        map.push_back (l);
    }

    int height = map.size();
    assert (height < MAXN && maxWidth < MAXN);

    vector <vector <bool>> isInternal (height, vector <bool> (maxWidth, 0));
    queue <Point> q;
    Point playerPos = {-1, -1};

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < maxWidth; ++x) {
            char c = map[y][x];
            if (c == PLAYER || c == PLAYERONGOAL) { 
                playerPos = {x, y}; 
                break; 
            }
        }

        if (playerPos.x != -1)
            break;
    }

    if (playerPos.x == -1) 
        return 0;

    isInternal[playerPos.y][playerPos.x] = 1;
    q.push (playerPos);

    while (!q.empty()) {
        Point cur = q.front();
        q.pop();

        for (int i = 0; i < 4; ++i) {
            int newx = cur.x + dx[i], newy = cur.y + dy[i];

            if (newx >= 0 && newx < maxWidth && newy >= 0 && newy < height) {
                if (map[newy][newx] != WALL && !isInternal[newy][newx]) {
                    isInternal[newy][newx] = 1;
                    q.push ({newx, newy});
                }
            }
        }
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < maxWidth; ++x) {
            if (!isInternal[y][x])
                map[y][x] = WALL;
        }
    }

    startState.boxes.clear();
    startState.numOfBoxes = 0;
    startState.stepCnt = 0;
    startState.path = "";

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < maxWidth; ++x) {
            char ch = map[y][x];

            if (ch == PLAYER) { 
                startState.player = {x, y}; 
                map[y][x] = FLOOR; 
            }
            else if (ch == PLAYERONGOAL) { 
                startState.player = {x, y}; 
                map[y][x] = GOAL; 
                goals.push_back ({x, y}); 
            }
            else if (ch == BOX) { 
                startState.boxes.push_back ({x, y}); 
                ++startState.numOfBoxes; 
                map[y][x] = FLOOR; 
            }
            else if (ch == BOXONGOAL) { 
                startState.boxes.push_back ({x, y}); 
                ++startState.numOfBoxes; 
                map[y][x] = GOAL; 
                goals.push_back ({x, y}); 
            }
            else if (ch == GOAL) 
                goals.push_back ({x, y});
        }
    }

    return 1;
}

int main (int argc, char **argv) {
    int rank, size;
    MPI_Init (&argc, &argv);
    MPI_Comm_rank (MPI_COMM_WORLD, &rank);
    MPI_Comm_size (MPI_COMM_WORLD, &size);

    if (size < 2) {
        if (rank == 0)
            cout << "This solver needs at least 2 processes\n";

        MPI_Finalize();
        return 0;
    }

    initZobrist();
    vector <string> map; State startState; vector <Point> goals; vector <vector <bool>> mapDeadlock;

    if (!loadMap (map, startState, goals)) {
        if (rank == 0)
            cout << "Failed to load the map\n";

        MPI_Finalize();
        return 0;
    }

    int height = map.size();
    int width = 0;

    for (const string &lines: map)
        width = max (width, (int) lines.size());

    getDeadlockMap (map, height, width, goals, mapDeadlock);

    if (rank == 0) {
        double startTime = MPI_Wtime();
        master (size, startState, goals);
        double endTime = MPI_Wtime();

        cout << "Search time: " << endTime-startTime << " s\n";
    }
    else {
        Worker (rank, size, map, mapDeadlock, goals);
    }

    MPI_Barrier (MPI_COMM_WORLD);

    MPI_Finalize ();
    return 0;
}

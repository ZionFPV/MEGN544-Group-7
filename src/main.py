import numpy as np
import RoboKDC as ro
import time
import Dynamics as d
import threading

d1 = d2 = d3 = 0.2
l1 = ro.createLink(0,d1,-np.pi/2,np.array([]),0,np.array([0,0,0.1]),0.1,np.array([[1,0,0],[0,1,0],[0,0,1]]))
l2 = ro.createLink(0,d2,np.pi/2,np.array([]),0,np.array([0,0,0.1]),0.1,np.array([[1,0,0],[0,1,0],[0,0,1]]))
l3 = ro.createLink(0,d3,0,np.array([]),0,np.array([0,0,0.1]),0.1,np.array([[1,0,0],[0,1,0],[0,0,1]]))
linkList = [l1,l2,l3]
paramList = np.array((0,0,0))
paramListDot = np.array((0,0,0))
paramListDDot = np.array((0,0,0))

boundary_conditions = ro.Boundary_Conditions(np.array((0,0,0)),np.array((0,0,0)),np.array((0,0,0)),np.array((0,0,0)),np.array((0,0,0))) # Default to all zeros to start

run = True
game_step = 0

# Run Simulation at 30 Hz
def run_simulation(player: d.User, game: d.Game, time_vect):
    total_steps=game.GetSteps()-1
    global game_step
    global run
    global paramList
    global paramListDot
    global paramListDDot
    while run:
        if game_step < total_steps:
            curr_time = time_vect[game_step]
            time.sleep(game.loopDelay)

            # TODO: Update to include utilizing jointTorques to change parameters
            for idx, link in enumerate(linkList):
                paramListDDot[idx] = link.inertia @ np.array((0,0,jointTorques[idx]))
                paramListDot[idx] = paramListDDot * game.loopDelay
                paramList[idx] = paramListDot * game.loopDelay

            player.UpdateInputs(
                player.mode,
                np.array([player.roll, player.pitch, player.yaw], dtype=float),
                np.array([player.rollrate, player.pitchrate, player.yawrate], dtype=float),
                curr_time,
            )
            game_step+=1


if __name__ == "__main__":
    # Run main loop
    # TODO: Trajectory Planning
    jointTorques = ro.newtonEuler(linkList,paramList,paramListDot,paramListDDot,boundary_conditions)

    player = d.User("User",0,0)
    game = d.Game(300.0,0,1.0/30.0)
    time_vect = np.linspace(0,300,300*30)

    # Create Simulation Thread
    stop_event = threading.Event()
    sim_thread = threading.Thread(
        target=lambda: (run_simulation(player, game, time_vect), stop_event.set()),
        daemon=True,
    )
    sim_thread.start()

    if KeyboardInterrupt():
        stop_event.set()
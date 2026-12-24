-- VoiceController: kinematic controller for the teaching robot (CoppeliaSim 4.10, Lua).
-- Attached as a child simulation script of /VoiceRobot. Python calls submit/heartbeat/stop/getStatus
-- through the ZeroMQ remote API (sim.callScriptFunction).
--
-- Motion: ideal planar kinematics in SIMULATION time, fixed speeds, clamped final increment.
-- Watchdog: an active command expires if no heartbeat arrives for more than 1 SYSTEM (wall) second.
sim = require 'sim'

local LINEAR_SPEED = 0.15     -- m/s
local YAW_SPEED = 0.6         -- rad/s
local WORKSPACE = 2.5         -- |x|, |y| limit for the robot centre (m)
local HEARTBEAT_TIMEOUT = 1.0 -- wall seconds
local MAX_DISTANCE, MIN_DISTANCE = 1.0, 0.01
local MAX_ANGLE, MIN_ANGLE = 180.0, 1.0
local ID_CACHE = 128

local robot, z0
local state, reason = 'idle', 'ready'
local cmd = nil                 -- active command
local seen, seenOrder = {}, {}  -- duplicate-ID cache

local function wrap(a) return math.atan2(math.sin(a), math.cos(a)) end

local function pose()
    local p = sim.getObjectPosition(robot, sim.handle_world)
    local o = sim.getObjectOrientation(robot, sim.handle_world)
    return p[1], p[2], o[3]
end

local function setPose(x, y, yaw)
    sim.setObjectPosition(robot, {x, y, z0}, sim.handle_world)
    sim.setObjectOrientation(robot, {0, 0, yaw}, sim.handle_world)
end

local function finish(newState, why)
    state, reason = newState, why
    if cmd then cmd.finished = sim.getSimulationTime() end
end

local function remember(id)
    seen[id] = true
    table.insert(seenOrder, id)
    if #seenOrder > ID_CACHE then seen[table.remove(seenOrder, 1)] = nil end
end

function sysCall_init()
    robot = sim.getObject('..')
    local p = sim.getObjectPosition(robot, sim.handle_world)
    z0 = p[3]
end

-- Remote API -----------------------------------------------------------------
function submit(id, action, distance, angle)
    if state == 'running' then return {accepted = false, reason = 'busy: another command is running'} end
    if type(id) ~= 'string' or id == '' then return {accepted = false, reason = 'missing id'} end
    if seen[id] then return {accepted = false, reason = 'duplicate id'} end
    local x, y, yaw = pose()
    local c = {id = id, action = action, x0 = x, y0 = y, yaw0 = yaw, done = 0,
               started = sim.getSimulationTime(), lastBeat = sim.getSystemTime()}
    if action == 'move' then
        if type(distance) ~= 'number' or math.abs(distance) < MIN_DISTANCE or math.abs(distance) > MAX_DISTANCE then
            return {accepted = false, reason = 'distance out of bounds'}
        end
        c.target, c.sign = math.abs(distance), (distance >= 0) and 1 or -1
    elseif action == 'turn' then
        if type(angle) ~= 'number' or math.abs(angle) < MIN_ANGLE or math.abs(angle) > MAX_ANGLE then
            return {accepted = false, reason = 'angle out of bounds'}
        end
        c.target, c.sign = math.rad(math.abs(angle)), (angle >= 0) and 1 or -1
    elseif action == 'stop' then
        remember(id)
        return stop()
    else
        return {accepted = false, reason = 'unsupported action'}
    end
    remember(id)
    cmd = c
    state, reason = 'running', action
    return {accepted = true, reason = 'started'}
end

function heartbeat(id)
    if cmd and state == 'running' and cmd.id == id then
        cmd.lastBeat = sim.getSystemTime()
        return true
    end
    return false  -- late heartbeats cannot restart an expired command
end

function stop()
    if state == 'running' then finish('stopped', 'stop requested') return {accepted = true, reason = 'stopped'} end
    return {accepted = true, reason = 'already ' .. state}
end

function getStatus()
    local x, y, yaw = pose()
    local s = {state = state, reason = reason, x = x, y = y, yaw_deg = math.deg(yaw),
               sim_time = sim.getSimulationTime()}
    if cmd then
        s.id, s.action, s.progress, s.target = cmd.id, cmd.action, cmd.done, cmd.target
        s.elapsed_sim_s = (cmd.finished or sim.getSimulationTime()) - cmd.started
    end
    return s
end

-- Motion -----------------------------------------------------------------------
function sysCall_actuation()
    if state ~= 'running' or not cmd then return end
    if sim.getSystemTime() - cmd.lastBeat > HEARTBEAT_TIMEOUT then
        finish('fault', 'heartbeat_timeout')
        return
    end
    local dt = sim.getSimulationTimeStep()
    local x, y, yaw = pose()
    if cmd.action == 'move' then
        local step = math.min(LINEAR_SPEED * dt, cmd.target - cmd.done)  -- clamp the final increment
        local nx = x + cmd.sign * step * math.cos(yaw)
        local ny = y + cmd.sign * step * math.sin(yaw)
        if math.abs(nx) > WORKSPACE or math.abs(ny) > WORKSPACE then
            finish('fault', 'workspace_limit')  -- stop BEFORE the update
            return
        end
        setPose(nx, ny, yaw)
        cmd.done = cmd.done + step
    else
        local step = math.min(YAW_SPEED * dt, cmd.target - cmd.done)
        setPose(x, y, wrap(yaw + cmd.sign * step))
        cmd.done = cmd.done + step
    end
    if cmd.done >= cmd.target - 1e-9 then finish('completed', 'target reached') end
end

function sysCall_cleanup()
end

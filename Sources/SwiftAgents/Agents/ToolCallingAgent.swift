// ToolCallingAgent.swift
// SwiftAgents Framework
//
// Tool-calling agent that uses structured LLM tool calling APIs.

import Foundation

// MARK: - ToolCallingAgent

/// An agent that uses structured LLM tool calling APIs for reliable tool invocation.
///
/// Unlike ReActAgent which parses tool calls from text output, ToolCallingAgent
/// leverages the LLM's native tool calling capabilities via `generateWithToolCalls()`
/// for more reliable and type-safe tool invocation.
///
/// The agent follows a loop-based execution pattern:
/// 1. Build prompt with system instructions + conversation history
/// 2. Call provider with tool definitions
/// 3. If tool calls requested, execute each tool and add results to history
/// 4. If no tool calls, return content as final answer
/// 5. Repeat until done or max iterations reached
///
/// Example:
/// ```swift
/// let agent = ToolCallingAgent(
///     tools: [WeatherTool(), CalculatorTool()],
///     instructions: "You are a helpful assistant with access to tools."
/// )
///
/// let result = try await agent.run("What's the weather in Tokyo?")
/// print(result.output)
/// ```
public actor ToolCallingAgent: Agent {
    // MARK: Public

    // MARK: - Agent Protocol Properties

    nonisolated public let tools: [any Tool]
    nonisolated public let instructions: String
    nonisolated public let configuration: AgentConfiguration
    nonisolated public let memory: (any Memory)?
    nonisolated public let inferenceProvider: (any InferenceProvider)?
    nonisolated public let inputGuardrails: [any InputGuardrail]
    nonisolated public let outputGuardrails: [any OutputGuardrail]
    nonisolated public let tracer: (any Tracer)?
    nonisolated public let guardrailRunnerConfiguration: GuardrailRunnerConfiguration

    /// Configured handoffs for this agent.
    nonisolated public var handoffs: [AnyHandoffConfiguration] { _handoffs }

    // MARK: - Initialization

    /// Creates a new ToolCallingAgent.
    /// - Parameters:
    ///   - tools: Tools available to the agent. Default: []
    ///   - instructions: System instructions defining agent behavior. Default: ""
    ///   - configuration: Agent configuration settings. Default: .default
    ///   - memory: Optional memory system. Default: nil
    ///   - inferenceProvider: Optional custom inference provider. Default: nil
    ///   - tracer: Optional tracer for observability. Default: nil
    ///   - inputGuardrails: Input validation guardrails. Default: []
    ///   - outputGuardrails: Output validation guardrails. Default: []
    ///   - guardrailRunnerConfiguration: Configuration for guardrail runner. Default: .default
    ///   - handoffs: Handoff configurations for multi-agent orchestration. Default: []
    public init(
        tools: [any Tool] = [],
        instructions: String = "",
        configuration: AgentConfiguration = .default,
        memory: (any Memory)? = nil,
        inferenceProvider: (any InferenceProvider)? = nil,
        tracer: (any Tracer)? = nil,
        inputGuardrails: [any InputGuardrail] = [],
        outputGuardrails: [any OutputGuardrail] = [],
        guardrailRunnerConfiguration: GuardrailRunnerConfiguration = .default,
        handoffs: [AnyHandoffConfiguration] = []
    ) {
        self.tools = tools
        self.instructions = instructions
        self.configuration = configuration
        self.memory = memory
        self.inferenceProvider = inferenceProvider
        self.tracer = tracer
        self.inputGuardrails = inputGuardrails
        self.outputGuardrails = outputGuardrails
        self.guardrailRunnerConfiguration = guardrailRunnerConfiguration
        _handoffs = handoffs
        toolRegistry = ToolRegistry(tools: tools)
    }

    // MARK: - Agent Protocol Methods

    /// Executes the agent with the given input and returns a result.
    /// - Parameters:
    ///   - input: The user's input/query.
    ///   - session: Optional session for conversation history management.
    ///   - hooks: Optional run hooks for observing agent execution events.
    /// - Returns: The result of the agent's execution.
    /// - Throws: `AgentError` if execution fails, or `GuardrailError` if guardrails trigger.
    public func run(_ input: String, session: (any Session)? = nil, hooks: (any RunHooks)? = nil) async throws -> AgentResult {
        guard !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw AgentError.invalidInput(reason: "Input cannot be empty")
        }

        // Notify hooks of agent start
        await hooks?.onAgentStart(context: nil, agent: self, input: input)

        do {
            // Run input guardrails
            let runner = GuardrailRunner(configuration: guardrailRunnerConfiguration)
            _ = try await runner.runInputGuardrails(inputGuardrails, input: input, context: nil)

            isCancelled = false
            let resultBuilder = AgentResult.Builder()
            _ = resultBuilder.start()

            // Load conversation history from session (limit to recent messages)
            var sessionHistory: [MemoryMessage] = []
            if let session {
                sessionHistory = try await session.getItems(limit: configuration.sessionHistoryLimit)
            }

            // Create user message for this turn
            let userMessage = MemoryMessage.user(input)

            // Store in memory (for AI context) if available
            if let mem = memory {
                // Add session history to memory
                for msg in sessionHistory {
                    await mem.add(msg)
                }
                await mem.add(userMessage)
            }

            // Execute the tool calling loop with session context
            let output = try await executeToolCallingLoop(
                input: input,
                sessionHistory: sessionHistory,
                resultBuilder: resultBuilder,
                hooks: hooks
            )

            _ = resultBuilder.setOutput(output)

            // Run output guardrails BEFORE storing in memory/session
            _ = try await runner.runOutputGuardrails(outputGuardrails, output: output, agent: self, context: nil)

            // Store turn in session (user + assistant messages)
            if let session {
                let assistantMessage = MemoryMessage.assistant(output)
                try await session.addItems([userMessage, assistantMessage])
            }

            // Only store output in memory if validation passed
            if let mem = memory {
                await mem.add(.assistant(output))
            }

            let result = resultBuilder.build()

            // Notify hooks of agent completion
            await hooks?.onAgentEnd(context: nil, agent: self, result: result)

            return result
        } catch {
            // Notify hooks of error
            await hooks?.onError(context: nil, agent: self, error: error)
            throw error
        }
    }

    /// Streams the agent's execution, yielding events as they occur.
    ///
    /// This method provides true streaming output by:
    /// 1. Yielding tool call events as they happen during the reasoning loop
    /// 2. Streaming the final response token-by-token using the provider's stream API
    ///
    /// - Parameters:
    ///   - input: The user's input/query.
    ///   - session: Optional session for conversation history management.
    ///   - hooks: Optional run hooks for observing agent execution events.
    /// - Returns: An async stream of agent events.
    nonisolated public func stream(_ input: String, session: (any Session)? = nil, hooks: (any RunHooks)? = nil) -> AsyncThrowingStream<AgentEvent, Error> {
        StreamHelper.makeTrackedStream(for: self) { agent, continuation in
            continuation.yield(.started(input: input))
            do {
                let result = try await agent.executeStreamingLoop(
                    input: input,
                    session: session,
                    hooks: hooks,
                    continuation: continuation
                )
                continuation.yield(.completed(result: result))
                continuation.finish()
            } catch let error as AgentError {
                continuation.yield(.failed(error: error))
                continuation.finish(throwing: error)
            } catch {
                let agentError = AgentError.internalError(reason: error.localizedDescription)
                continuation.yield(.failed(error: agentError))
                continuation.finish(throwing: error)
            }
        }
    }

    /// Cancels any ongoing execution.
    public func cancel() async {
        isCancelled = true
        currentTask?.cancel()
        currentTask = nil
    }

    // MARK: Private

    // MARK: - Conversation History

    private enum ConversationMessage: Sendable {
        case system(String)
        case user(String)
        case assistant(String)
        case toolResult(toolName: String, result: String)

        var formatted: String {
            switch self {
            case let .system(content):
                "[System]: \(content)"
            case let .user(content):
                "[User]: \(content)"
            case let .assistant(content):
                "[Assistant]: \(content)"
            case let .toolResult(toolName, result):
                "[Tool Result - \(toolName)]: \(result)"
            }
        }
    }

    private let _handoffs: [AnyHandoffConfiguration]

    // MARK: - Internal State

    private var isCancelled: Bool = false
    private var currentTask: Task<Void, Never>?
    private let toolRegistry: ToolRegistry

    // MARK: - Tool Calling Loop Implementation

    private func executeToolCallingLoop(
        input: String,
        sessionHistory: [MemoryMessage] = [],
        resultBuilder: AgentResult.Builder,
        hooks: (any RunHooks)? = nil
    ) async throws -> String {
        var iteration = 0
        var conversationHistory = buildInitialConversationHistory(sessionHistory: sessionHistory, input: input)
        let startTime = ContinuousClock.now
        let systemMessage = buildSystemMessage()

        while iteration < configuration.maxIterations {
            iteration += 1
            _ = resultBuilder.incrementIteration()

            try checkCancellationAndTimeout(startTime: startTime)

            let prompt = buildPrompt(from: conversationHistory)
            let toolDefinitions = await toolRegistry.definitions

            // If no tools defined, generate without tool calling
            if toolDefinitions.isEmpty {
                return try await generateWithoutTools(prompt: prompt, systemPrompt: systemMessage, hooks: hooks)
            }

            // Generate response with tool calls
            let response = try await generateWithTools(prompt: prompt, tools: toolDefinitions, systemPrompt: systemMessage, hooks: hooks)

            if response.hasToolCalls {
                try await processToolCalls(
                    response: response,
                    conversationHistory: &conversationHistory,
                    resultBuilder: resultBuilder,
                    hooks: hooks
                )
            } else {
                guard let content = response.content else {
                    throw AgentError.generationFailed(reason: "Model returned no content or tool calls")
                }
                return content
            }
        }

        throw AgentError.maxIterationsExceeded(iterations: iteration)
    }

    /// Builds the initial conversation history from session history and user input.
    private func buildInitialConversationHistory(sessionHistory: [MemoryMessage], input: String) -> [ConversationMessage] {
        var history: [ConversationMessage] = []
        history.append(.system(buildSystemMessage()))

        for msg in sessionHistory {
            switch msg.role {
            case .user: history.append(.user(msg.content))
            case .assistant: history.append(.assistant(msg.content))
            case .system: history.append(.system(msg.content))
            case .tool: history.append(.toolResult(toolName: "previous", result: msg.content))
            }
        }

        history.append(.user(input))
        return history
    }

    /// Checks for cancellation and timeout conditions.
    private func checkCancellationAndTimeout(startTime: ContinuousClock.Instant) throws {
        try Task.checkCancellation()
        if isCancelled { throw AgentError.cancelled }

        let elapsed = ContinuousClock.now - startTime
        if elapsed > configuration.timeout {
            throw AgentError.timeout(duration: configuration.timeout)
        }
    }

    /// Generates a response without tool calling.
    private func generateWithoutTools(prompt: String, systemPrompt: String, hooks: (any RunHooks)?) async throws -> String {
        guard let provider = inferenceProvider else {
            throw AgentError.inferenceProviderUnavailable(reason: "No inference provider configured.")
        }

        await hooks?.onLLMStart(context: nil, agent: self, systemPrompt: systemPrompt, inputMessages: [MemoryMessage.user(prompt)])

        let content = try await provider.generate(
            prompt: prompt,
            options: InferenceOptions(temperature: configuration.temperature, maxTokens: configuration.maxTokens)
        )

        await hooks?.onLLMEnd(context: nil, agent: self, response: content, usage: nil)
        return content
    }

    /// Processes tool calls from the model response.
    private func processToolCalls(
        response: InferenceResponse,
        conversationHistory: inout [ConversationMessage],
        resultBuilder: AgentResult.Builder,
        hooks: (any RunHooks)?
    ) async throws {
        let toolCallSummary = response.toolCalls.map { "Calling tool: \($0.name)" }.joined(separator: ", ")
        conversationHistory.append(.assistant(response.content ?? toolCallSummary))

        for parsedCall in response.toolCalls {
            try await executeSingleToolCall(
                parsedCall: parsedCall,
                conversationHistory: &conversationHistory,
                resultBuilder: resultBuilder,
                hooks: hooks
            )
        }
    }

    /// Executes a single tool call and updates conversation history.
    private func executeSingleToolCall(
        parsedCall: InferenceResponse.ParsedToolCall,
        conversationHistory: inout [ConversationMessage],
        resultBuilder: AgentResult.Builder,
        hooks: (any RunHooks)?
    ) async throws {
        let toolCall = ToolCall(toolName: parsedCall.name, arguments: parsedCall.arguments)
        _ = resultBuilder.addToolCall(toolCall)

        let callStartTime = ContinuousClock.now
        do {
            if let tool = await toolRegistry.tool(named: parsedCall.name) {
                await hooks?.onToolStart(context: nil, agent: self, tool: tool, arguments: parsedCall.arguments)
            }

            let toolOutput = try await toolRegistry.execute(toolNamed: parsedCall.name, arguments: parsedCall.arguments, agent: self, context: nil)
            let duration = ContinuousClock.now - callStartTime

            if let tool = await toolRegistry.tool(named: parsedCall.name) {
                await hooks?.onToolEnd(context: nil, agent: self, tool: tool, result: toolOutput)
            }

            _ = resultBuilder.addToolResult(ToolResult.success(callId: toolCall.id, output: toolOutput, duration: duration))
            conversationHistory.append(.toolResult(toolName: parsedCall.name, result: toolOutput.description))
        } catch {
            let duration = ContinuousClock.now - callStartTime
            let errorMessage = (error as? AgentError)?.localizedDescription ?? error.localizedDescription

            _ = resultBuilder.addToolResult(ToolResult.failure(callId: toolCall.id, error: errorMessage, duration: duration))
            conversationHistory.append(.toolResult(toolName: parsedCall.name, result: "[TOOL ERROR] Execution failed: \(errorMessage). Please try a different approach or tool."))

            if configuration.stopOnToolError {
                throw AgentError.toolExecutionFailed(toolName: parsedCall.name, underlyingError: errorMessage)
            }
        }
    }

    // MARK: - Streaming Execution

    /// Executes the agent with streaming output, yielding events as they occur.
    ///
    /// This method provides true streaming by:
    /// 1. Running the tool calling loop and yielding tool events
    /// 2. Streaming the final response using the provider's stream API
    ///
    /// - Parameters:
    ///   - input: The user's input/query.
    ///   - session: Optional session for conversation history management.
    ///   - hooks: Optional run hooks for observing agent execution events.
    ///   - continuation: The stream continuation to yield events to.
    /// - Returns: The final agent result.
    func executeStreamingLoop(
        input: String,
        session: (any Session)?,
        hooks: (any RunHooks)?,
        continuation: AsyncThrowingStream<AgentEvent, Error>.Continuation
    ) async throws -> AgentResult {
        guard !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw AgentError.invalidInput(reason: "Input cannot be empty")
        }

        // Notify hooks of agent start
        await hooks?.onAgentStart(context: nil, agent: self, input: input)

        do {
            // Run input guardrails
            let runner = GuardrailRunner(configuration: guardrailRunnerConfiguration)
            _ = try await runner.runInputGuardrails(inputGuardrails, input: input, context: nil)

            isCancelled = false
            let resultBuilder = AgentResult.Builder()
            _ = resultBuilder.start()

            // Load conversation history from session
            var sessionHistory: [MemoryMessage] = []
            if let session {
                sessionHistory = try await session.getItems(limit: configuration.sessionHistoryLimit)
            }

            // Create user message for this turn
            let userMessage = MemoryMessage.user(input)

            // Store in memory if available
            if let mem = memory {
                for msg in sessionHistory {
                    await mem.add(msg)
                }
                await mem.add(userMessage)
            }

            // Execute the streaming tool calling loop
            let output = try await executeStreamingToolCallingLoop(
                input: input,
                sessionHistory: sessionHistory,
                resultBuilder: resultBuilder,
                hooks: hooks,
                continuation: continuation
            )

            _ = resultBuilder.setOutput(output)

            // Run output guardrails
            _ = try await runner.runOutputGuardrails(outputGuardrails, output: output, agent: self, context: nil)

            // Store turn in session
            if let session {
                let assistantMessage = MemoryMessage.assistant(output)
                try await session.addItems([userMessage, assistantMessage])
            }

            // Store output in memory
            if let mem = memory {
                await mem.add(.assistant(output))
            }

            let result = resultBuilder.build()
            await hooks?.onAgentEnd(context: nil, agent: self, result: result)
            return result
        } catch {
            await hooks?.onError(context: nil, agent: self, error: error)
            throw error
        }
    }

    /// Executes the tool calling loop with streaming output.
    ///
    /// This method uses `streamWithToolCalls` to provide true streaming for both
    /// content and tool call detection in a single API call.
    private func executeStreamingToolCallingLoop(
        input: String,
        sessionHistory: [MemoryMessage] = [],
        resultBuilder: AgentResult.Builder,
        hooks: (any RunHooks)?,
        continuation: AsyncThrowingStream<AgentEvent, Error>.Continuation
    ) async throws -> String {
        var iteration = 0
        var conversationHistory = buildInitialConversationHistory(sessionHistory: sessionHistory, input: input)
        let startTime = ContinuousClock.now
        let systemMessage = buildSystemMessage()

        while iteration < configuration.maxIterations {
            iteration += 1
            _ = resultBuilder.incrementIteration()
            continuation.yield(.iterationStarted(number: iteration))

            try checkCancellationAndTimeout(startTime: startTime)

            let prompt = buildPrompt(from: conversationHistory)
            let toolDefinitions = await toolRegistry.definitions

            // If no tools defined, stream the final response directly
            if toolDefinitions.isEmpty {
                let output = try await streamFinalResponse(
                    prompt: prompt,
                    systemPrompt: systemMessage,
                    hooks: hooks,
                    continuation: continuation
                )
                continuation.yield(.iterationCompleted(number: iteration))
                return output
            }

            // Use streaming with tool calls for true streaming
            let streamResult = try await streamWithToolCallsAndProcess(
                prompt: prompt,
                tools: toolDefinitions,
                systemPrompt: systemMessage,
                hooks: hooks,
                continuation: continuation
            )

            if !streamResult.toolCalls.isEmpty {
                // Process tool calls
                try await processStreamingToolCallsFromResult(
                    toolCalls: streamResult.toolCalls,
                    contentSoFar: streamResult.content,
                    conversationHistory: &conversationHistory,
                    resultBuilder: resultBuilder,
                    hooks: hooks,
                    continuation: continuation
                )
                continuation.yield(.iterationCompleted(number: iteration))
                // Continue loop to get final response after tool execution
            } else {
                // No tool calls - this is the final response
                continuation.yield(.iterationCompleted(number: iteration))
                return streamResult.content
            }
        }

        throw AgentError.maxIterationsExceeded(iterations: iteration)
    }

    /// Result of streaming with tool calls
    private struct StreamWithToolCallsResult {
        let content: String
        let toolCalls: [StreamingToolCall]
        let finishReason: String?
    }

    /// Streams a response with tool calls and returns the accumulated result.
    private func streamWithToolCallsAndProcess(
        prompt: String,
        tools: [ToolDefinition],
        systemPrompt: String,
        hooks: (any RunHooks)?,
        continuation: AsyncThrowingStream<AgentEvent, Error>.Continuation
    ) async throws -> StreamWithToolCallsResult {
        guard let provider = inferenceProvider else {
            throw AgentError.inferenceProviderUnavailable(reason: "No inference provider configured.")
        }

        await hooks?.onLLMStart(context: nil, agent: self, systemPrompt: systemPrompt, inputMessages: [MemoryMessage.user(prompt)])

        let options = InferenceOptions(
            temperature: configuration.temperature,
            maxTokens: configuration.maxTokens
        )

        var accumulatedContent = ""
        var toolCalls: [StreamingToolCall] = []
        var finishReason: String?

        let stream = provider.streamWithToolCalls(prompt: prompt, tools: tools, options: options)

        for try await event in stream {
            switch event {
            case .contentDelta(let delta):
                accumulatedContent += delta
                continuation.yield(.outputChunk(chunk: delta))

            case .toolCallStarted(let id, let name):
                let toolCall = ToolCall(toolName: name, arguments: [:])
                continuation.yield(.toolCallStarted(call: toolCall))

            case .toolCallArgumentsDelta:
                // Arguments are accumulated by the provider, we just track progress
                break

            case .finished(let reason, let completedToolCalls):
                finishReason = reason
                toolCalls = completedToolCalls
            }
        }

        await hooks?.onLLMEnd(context: nil, agent: self, response: accumulatedContent, usage: nil)

        return StreamWithToolCallsResult(
            content: accumulatedContent,
            toolCalls: toolCalls,
            finishReason: finishReason
        )
    }

    /// Processes tool calls from streaming result.
    private func processStreamingToolCallsFromResult(
        toolCalls: [StreamingToolCall],
        contentSoFar: String,
        conversationHistory: inout [ConversationMessage],
        resultBuilder: AgentResult.Builder,
        hooks: (any RunHooks)?,
        continuation: AsyncThrowingStream<AgentEvent, Error>.Continuation
    ) async throws {
        // Add assistant message with content and tool call info
        let toolCallSummary = toolCalls.map { "Calling tool: \($0.name)" }.joined(separator: ", ")
        conversationHistory.append(.assistant(contentSoFar.isEmpty ? toolCallSummary : contentSoFar))

        for streamingCall in toolCalls {
            // Parse arguments from JSON string
            var arguments: [String: SendableValue] = [:]
            if let argsData = streamingCall.arguments.data(using: .utf8),
               let argsDict = try? JSONSerialization.jsonObject(with: argsData) as? [String: Any] {
                for (key, value) in argsDict {
                    if let s = value as? String { arguments[key] = .string(s) }
                    else if let i = value as? Int { arguments[key] = .int(i) }
                    else if let d = value as? Double { arguments[key] = .double(d) }
                    else if let b = value as? Bool { arguments[key] = .bool(b) }
                }
            }

            let toolCall = ToolCall(toolName: streamingCall.name, arguments: arguments)
            _ = resultBuilder.addToolCall(toolCall)

            // Tool call started event was already emitted during streaming
            // Now execute the tool

            let callStartTime = ContinuousClock.now
            do {
                if let tool = await toolRegistry.tool(named: streamingCall.name) {
                    await hooks?.onToolStart(context: nil, agent: self, tool: tool, arguments: arguments)
                }

                let toolOutput = try await toolRegistry.execute(
                    toolNamed: streamingCall.name,
                    arguments: arguments,
                    agent: self,
                    context: nil
                )
                let duration = ContinuousClock.now - callStartTime

                if let tool = await toolRegistry.tool(named: streamingCall.name) {
                    await hooks?.onToolEnd(context: nil, agent: self, tool: tool, result: toolOutput)
                }

                let result = ToolResult.success(callId: toolCall.id, output: toolOutput, duration: duration)
                _ = resultBuilder.addToolResult(result)
                conversationHistory.append(.toolResult(toolName: streamingCall.name, result: toolOutput.description))

                continuation.yield(.toolCallCompleted(call: toolCall, result: result))
            } catch {
                let duration = ContinuousClock.now - callStartTime
                let errorMessage = (error as? AgentError)?.localizedDescription ?? error.localizedDescription

                let result = ToolResult.failure(callId: toolCall.id, error: errorMessage, duration: duration)
                _ = resultBuilder.addToolResult(result)
                conversationHistory.append(.toolResult(toolName: streamingCall.name, result: "[TOOL ERROR] Execution failed: \(errorMessage). Please try a different approach or tool."))

                let agentError = AgentError.toolExecutionFailed(toolName: streamingCall.name, underlyingError: errorMessage)
                continuation.yield(.toolCallFailed(call: toolCall, error: agentError))

                if configuration.stopOnToolError {
                    throw agentError
                }
            }
        }
    }

    /// Streams the final response using the provider's streaming API.
    private func streamFinalResponse(
        prompt: String,
        systemPrompt: String,
        hooks: (any RunHooks)?,
        continuation: AsyncThrowingStream<AgentEvent, Error>.Continuation
    ) async throws -> String {
        guard let provider = inferenceProvider else {
            throw AgentError.inferenceProviderUnavailable(reason: "No inference provider configured.")
        }

        await hooks?.onLLMStart(context: nil, agent: self, systemPrompt: systemPrompt, inputMessages: [MemoryMessage.user(prompt)])

        let options = InferenceOptions(
            temperature: configuration.temperature,
            maxTokens: configuration.maxTokens
        )

        var fullContent = ""
        let stream = provider.stream(prompt: prompt, options: options)

        for try await chunk in stream {
            fullContent += chunk
            continuation.yield(.outputChunk(chunk: chunk))
        }

        await hooks?.onLLMEnd(context: nil, agent: self, response: fullContent, usage: nil)
        return fullContent
    }

    /// Processes tool calls with streaming event emission.
    private func processStreamingToolCalls(
        response: InferenceResponse,
        conversationHistory: inout [ConversationMessage],
        resultBuilder: AgentResult.Builder,
        hooks: (any RunHooks)?,
        continuation: AsyncThrowingStream<AgentEvent, Error>.Continuation
    ) async throws {
        let toolCallSummary = response.toolCalls.map { "Calling tool: \($0.name)" }.joined(separator: ", ")
        conversationHistory.append(.assistant(response.content ?? toolCallSummary))

        for parsedCall in response.toolCalls {
            try await executeStreamingSingleToolCall(
                parsedCall: parsedCall,
                conversationHistory: &conversationHistory,
                resultBuilder: resultBuilder,
                hooks: hooks,
                continuation: continuation
            )
        }
    }

    /// Executes a single tool call with streaming event emission.
    private func executeStreamingSingleToolCall(
        parsedCall: InferenceResponse.ParsedToolCall,
        conversationHistory: inout [ConversationMessage],
        resultBuilder: AgentResult.Builder,
        hooks: (any RunHooks)?,
        continuation: AsyncThrowingStream<AgentEvent, Error>.Continuation
    ) async throws {
        let toolCall = ToolCall(toolName: parsedCall.name, arguments: parsedCall.arguments)
        _ = resultBuilder.addToolCall(toolCall)

        // Emit tool call started event
        continuation.yield(.toolCallStarted(call: toolCall))

        let callStartTime = ContinuousClock.now
        do {
            if let tool = await toolRegistry.tool(named: parsedCall.name) {
                await hooks?.onToolStart(context: nil, agent: self, tool: tool, arguments: parsedCall.arguments)
            }

            let toolOutput = try await toolRegistry.execute(
                toolNamed: parsedCall.name,
                arguments: parsedCall.arguments,
                agent: self,
                context: nil
            )
            let duration = ContinuousClock.now - callStartTime

            if let tool = await toolRegistry.tool(named: parsedCall.name) {
                await hooks?.onToolEnd(context: nil, agent: self, tool: tool, result: toolOutput)
            }

            let result = ToolResult.success(callId: toolCall.id, output: toolOutput, duration: duration)
            _ = resultBuilder.addToolResult(result)
            conversationHistory.append(.toolResult(toolName: parsedCall.name, result: toolOutput.description))

            // Emit tool call completed event
            continuation.yield(.toolCallCompleted(call: toolCall, result: result))
        } catch {
            let duration = ContinuousClock.now - callStartTime
            let errorMessage = (error as? AgentError)?.localizedDescription ?? error.localizedDescription

            let result = ToolResult.failure(callId: toolCall.id, error: errorMessage, duration: duration)
            _ = resultBuilder.addToolResult(result)
            conversationHistory.append(.toolResult(toolName: parsedCall.name, result: "[TOOL ERROR] Execution failed: \(errorMessage). Please try a different approach or tool."))

            // Emit tool call failed event
            let agentError = AgentError.toolExecutionFailed(toolName: parsedCall.name, underlyingError: errorMessage)
            continuation.yield(.toolCallFailed(call: toolCall, error: agentError))

            if configuration.stopOnToolError {
                throw agentError
            }
        }
    }

    // MARK: - Prompt Building

    private func buildSystemMessage() -> String {
        if instructions.isEmpty {
            "You are a helpful AI assistant with access to tools."
        } else {
            instructions
        }
    }

    private func buildPrompt(from history: [ConversationMessage]) -> String {
        history.map(\.formatted).joined(separator: "\n\n")
    }

    // MARK: - Response Generation

    private func generateWithTools(
        prompt: String,
        tools: [ToolDefinition],
        systemPrompt: String,
        hooks: (any RunHooks)? = nil
    ) async throws -> InferenceResponse {
        guard let provider = inferenceProvider else {
            throw AgentError.inferenceProviderUnavailable(
                reason: "No inference provider configured. Please provide an InferenceProvider."
            )
        }

        let options = InferenceOptions(
            temperature: configuration.temperature,
            maxTokens: configuration.maxTokens
        )

        // Notify hooks of LLM start
        await hooks?.onLLMStart(context: nil, agent: self, systemPrompt: systemPrompt, inputMessages: [MemoryMessage.user(prompt)])

        let response = try await provider.generateWithToolCalls(
            prompt: prompt,
            tools: tools,
            options: options
        )

        // Notify hooks of LLM end
        let responseContent = response.content ?? ""
        await hooks?.onLLMEnd(context: nil, agent: self, response: responseContent, usage: response.usage)

        return response
    }
}

// MARK: ToolCallingAgent.Builder

public extension ToolCallingAgent {
    /// Builder for creating ToolCallingAgent instances with a fluent API.
    ///
    /// Uses value semantics (struct) for Swift 6 concurrency safety.
    ///
    /// Example:
    /// ```swift
    /// let agent = ToolCallingAgent.Builder()
    ///     .tools([WeatherTool(), CalculatorTool()])
    ///     .instructions("You are a helpful assistant.")
    ///     .configuration(.default.maxIterations(5))
    ///     .build()
    /// ```
    struct Builder: Sendable {
        // MARK: Public

        // MARK: - Initialization

        /// Creates a new builder.
        public init() {}

        // MARK: - Builder Methods

        /// Sets the tools.
        /// - Parameter tools: The tools to use.
        /// - Returns: A new builder with the tools set.
        @discardableResult
        public func tools(_ tools: [any Tool]) -> Builder {
            var copy = self
            copy._tools = tools
            return copy
        }

        /// Adds a tool.
        /// - Parameter tool: The tool to add.
        /// - Returns: A new builder with the tool added.
        @discardableResult
        public func addTool(_ tool: any Tool) -> Builder {
            var copy = self
            copy._tools.append(tool)
            return copy
        }

        /// Adds built-in tools.
        /// - Returns: A new builder with built-in tools added.
        @discardableResult
        public func withBuiltInTools() -> Builder {
            var copy = self
            copy._tools.append(contentsOf: BuiltInTools.all)
            return copy
        }

        /// Sets the instructions.
        /// - Parameter instructions: The system instructions.
        /// - Returns: A new builder with the instructions set.
        @discardableResult
        public func instructions(_ instructions: String) -> Builder {
            var copy = self
            copy._instructions = instructions
            return copy
        }

        /// Sets the configuration.
        /// - Parameter configuration: The agent configuration.
        /// - Returns: A new builder with the configuration set.
        @discardableResult
        public func configuration(_ configuration: AgentConfiguration) -> Builder {
            var copy = self
            copy._configuration = configuration
            return copy
        }

        /// Sets the memory system.
        /// - Parameter memory: The memory to use.
        /// - Returns: A new builder with the memory set.
        @discardableResult
        public func memory(_ memory: any Memory) -> Builder {
            var copy = self
            copy._memory = memory
            return copy
        }

        /// Sets the inference provider.
        /// - Parameter provider: The provider to use.
        /// - Returns: A new builder with the provider set.
        @discardableResult
        public func inferenceProvider(_ provider: any InferenceProvider) -> Builder {
            var copy = self
            copy._inferenceProvider = provider
            return copy
        }

        /// Sets the tracer for observability.
        /// - Parameter tracer: The tracer to use.
        /// - Returns: A new builder with the tracer set.
        @discardableResult
        public func tracer(_ tracer: any Tracer) -> Builder {
            var copy = self
            copy._tracer = tracer
            return copy
        }

        /// Sets the input guardrails.
        /// - Parameter guardrails: The input guardrails to use.
        /// - Returns: A new builder with the guardrails set.
        @discardableResult
        public func inputGuardrails(_ guardrails: [any InputGuardrail]) -> Builder {
            var copy = self
            copy._inputGuardrails = guardrails
            return copy
        }

        /// Adds an input guardrail.
        /// - Parameter guardrail: The guardrail to add.
        /// - Returns: A new builder with the guardrail added.
        @discardableResult
        public func addInputGuardrail(_ guardrail: any InputGuardrail) -> Builder {
            var copy = self
            copy._inputGuardrails.append(guardrail)
            return copy
        }

        /// Sets the output guardrails.
        /// - Parameter guardrails: The output guardrails to use.
        /// - Returns: A new builder with the guardrails set.
        @discardableResult
        public func outputGuardrails(_ guardrails: [any OutputGuardrail]) -> Builder {
            var copy = self
            copy._outputGuardrails = guardrails
            return copy
        }

        /// Adds an output guardrail.
        /// - Parameter guardrail: The guardrail to add.
        /// - Returns: A new builder with the guardrail added.
        @discardableResult
        public func addOutputGuardrail(_ guardrail: any OutputGuardrail) -> Builder {
            var copy = self
            copy._outputGuardrails.append(guardrail)
            return copy
        }

        /// Sets the guardrail runner configuration.
        /// - Parameter configuration: The guardrail runner configuration.
        /// - Returns: A new builder with the updated configuration.
        @discardableResult
        public func guardrailRunnerConfiguration(_ configuration: GuardrailRunnerConfiguration) -> Builder {
            var copy = self
            copy._guardrailRunnerConfiguration = configuration
            return copy
        }

        /// Sets the handoff configurations.
        /// - Parameter handoffs: The handoff configurations to use.
        /// - Returns: A new builder with the updated handoffs.
        @discardableResult
        public func handoffs(_ handoffs: [AnyHandoffConfiguration]) -> Builder {
            var copy = self
            copy._handoffs = handoffs
            return copy
        }

        /// Adds a handoff configuration.
        /// - Parameter handoff: The handoff configuration to add.
        /// - Returns: A new builder with the handoff added.
        @discardableResult
        public func addHandoff(_ handoff: AnyHandoffConfiguration) -> Builder {
            var copy = self
            copy._handoffs.append(handoff)
            return copy
        }

        /// Builds the agent.
        /// - Returns: A new ToolCallingAgent instance.
        public func build() -> ToolCallingAgent {
            ToolCallingAgent(
                tools: _tools,
                instructions: _instructions,
                configuration: _configuration,
                memory: _memory,
                inferenceProvider: _inferenceProvider,
                tracer: _tracer,
                inputGuardrails: _inputGuardrails,
                outputGuardrails: _outputGuardrails,
                guardrailRunnerConfiguration: _guardrailRunnerConfiguration,
                handoffs: _handoffs
            )
        }

        // MARK: Private

        private var _tools: [any Tool] = []
        private var _instructions: String = ""
        private var _configuration: AgentConfiguration = .default
        private var _memory: (any Memory)?
        private var _inferenceProvider: (any InferenceProvider)?
        private var _tracer: (any Tracer)?
        private var _inputGuardrails: [any InputGuardrail] = []
        private var _outputGuardrails: [any OutputGuardrail] = []
        private var _guardrailRunnerConfiguration: GuardrailRunnerConfiguration = .default
        private var _handoffs: [AnyHandoffConfiguration] = []
    }
}

// MARK: - ToolCallingAgent DSL Extension

public extension ToolCallingAgent {
    /// Creates a ToolCallingAgent using the declarative builder DSL.
    ///
    /// Example:
    /// ```swift
    /// let agent = ToolCallingAgent {
    ///     Instructions("You are a helpful assistant.")
    ///
    ///     Tools {
    ///         WeatherTool()
    ///         CalculatorTool()
    ///     }
    ///
    ///     Configuration(.default.maxIterations(5))
    /// }
    /// ```
    ///
    /// - Parameter content: A closure that builds the agent components.
    init(@AgentBuilder _ content: () -> AgentBuilder.Components) {
        let components = content()
        self.init(
            tools: components.tools,
            instructions: components.instructions ?? "",
            configuration: components.configuration ?? .default,
            memory: components.memory,
            inferenceProvider: components.inferenceProvider,
            tracer: components.tracer,
            inputGuardrails: components.inputGuardrails,
            outputGuardrails: components.outputGuardrails,
            guardrailRunnerConfiguration: components.guardrailRunnerConfiguration ?? .default,
            handoffs: components.handoffs
        )
    }
}

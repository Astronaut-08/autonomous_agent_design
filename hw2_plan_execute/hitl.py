from langgraph.types import interrupt, Command
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama

llm = ChatOllama(model='gemini-3.8-flash') # для Gemini 3 temperature залишаємо за замовчуванням (1.0)

# ── Executor з HITL ──────────────────────────────────────────────
RISKY_TOOLS = {'book_hotel'} # Набір ризикових tools

def executor_with_hitl(state: PlanExecuteState) -> dict:
  """Executor з interrupt для ризикових tools."""
  step_idx = state['current_step']
  plan = state['plan']

  if step_idx >= len(plan):
    return {'completed': True}

  current_step = plan[step_idx]
  llm_with_tools = llm.bind_tools(tools + [book_hotel])
  response = llm_with_tools.invoke(
    f'Виконай крок: {current_step}\nРезультати: {state["results"]}'
  )

  # Перевірити, чи tool ризиковий
  if hasattr(response, 'tool_calls') and response.tool_calls:
    for tc in response.tool_calls:
      if tc['name'] in RISKY_TOOLS:
        # ── INTERRUPT: зупинити для підтвердження ────────
        approval = interrupt({
          'action': tc['name'],
          'args': tc['args'],
          'message': (
            f'Підтвердіть ризикову дію:\n'
            f'Tool: {tc["name"]}\n'
            f'Параметри: {tc["args"]}'
          ),
        })

        if isinstance(approval, dict) and approval.get('approved'):
          # Виконати tool після підтвердження
          tool_fn = tools_by_name.get(tc['name'], book_hotel)
          result = tool_fn.invoke(tc['args'])
          # Повертаємо результат tool, НЕ перезаписуємо response.content
          return {
            'current_step': step_idx + 1,
            'results': [*state['results'], f'Крок {step_idx+1}: {tc["name"]}: {result}'],
            'messages': [AIMessage(content=f'Крок {step_idx+1}: {result}')],
          }
        else:
          result = f'Відхилено оператором: {approval.get("reason", "") if isinstance(approval, dict) else ""}'
          return {
            'current_step': step_idx + 1,
            'results': [*state['results'], f'Крок {step_idx+1}: {result}'],
            'messages': [AIMessage(content=result)],
          }

  result = response.text
  return {
    'current_step': step_idx + 1,
    'results': [*state['results'], f'Крок {step_idx+1}: {result}'],
    'messages': [AIMessage(content=f'Крок {step_idx+1}: {result}')],
  }

from langgraph.types import Command

# ── Запуск агента (зупиниться на interrupt) ──────────────────────
config = {'configurable': {'thread_id': 'hitl-demo'}}

# Компілюємо з checkpointer (обов'язково для HITL!)
app_hitl = graph.compile(checkpointer=saver)

# Запуск — агент зупиниться при виклику ризикового tool
# result = app_hitl.invoke(initial_state, config=config)

# ── Людина вирішує ───────────────────────────────────────────────
# Показати деталі: result['__interrupt__'] (або app_hitl.get_state(config).tasks)
# Людина натискає "Approve" або "Reject"

# Approve:
# app_hitl.invoke(Command(resume={'approved': True}), config=config)

# Reject:
# app_hitl.invoke(
#  Command(resume={'approved': False, 'reason': 'Занадто дорого'}),
#  config=config,
# )

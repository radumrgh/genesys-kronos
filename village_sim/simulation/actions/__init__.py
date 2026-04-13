from .move import handle_move
from .eat import handle_eat
from .rest import handle_rest
from .talk import handle_talk
from .investigate import handle_investigate
from .gather import handle_gather
from .trade import handle_trade

from .reproduce import handle_reproduce
from .read import handle_read
from .write import handle_write
from .tax import handle_tax
from .enforce import handle_enforce

__all__ = [
    "handle_move",
    "handle_eat",
    "handle_rest",
    "handle_talk",
    "handle_investigate",
    "handle_gather",
    "handle_trade",
    "handle_reproduce",
    "handle_read",
    "handle_write",
    "handle_tax",
    "handle_enforce",
]
